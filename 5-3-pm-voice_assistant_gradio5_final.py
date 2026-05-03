#!/usr/bin/env python3
"""
Voice Assistant App - Gradio 5 Final Version
修复：
1. 双引号内的句子不分割
2. ** 开头的行忽略（Markdown 列表项）
3. **加粗** 标记移除（保留文本内容）
4. 行内 ** 到行尾的内容移除
5. Now Playing 逐句显示，不合并
"""

import os
import threading
import subprocess
import logging
import time
import re
from typing import List, Tuple, Optional

import gradio as gr

# ==================== Configuration ====================
PIPER_BIN = '/home/test/my-venv/venv-3.12/bin/piper'
PIPER_MODEL = '/home/test/.local/share/piper/models/en_US-lessac-high.onnx'
PIPER_MAX_CHARS = 4000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

# ==================== State Management ====================
class AppState:
    def __init__(self):
        self.lines_cache = {}
        self.cache_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.current_thread: Optional[threading.Thread] = None
        self.thread_lock = threading.Lock()
        self.current_procs = {"piper": None, "paplay": None}
        self.procs_lock = threading.Lock()
        self.now_playing = ""
        self.now_playing_lock = threading.Lock()
        self.now_playing_nonce = 0
        self.nonce_lock = threading.Lock()

    def reset_stop(self):
        self.stop_event.clear()

    def request_stop(self):
        self.stop_event.set()

    def is_stopped(self) -> bool:
        return self.stop_event.is_set()

    def set_now_playing(self, text: str):
        with self.now_playing_lock:
            self.now_playing = text
        with self.nonce_lock:
            self.now_playing_nonce += 1

    def get_now_playing(self) -> str:
        with self.now_playing_lock:
            text = self.now_playing
        with self.nonce_lock:
            nonce = self.now_playing_nonce
        return f"{text} [{nonce}]"

    def clear_now_playing(self):
        with self.now_playing_lock:
            self.now_playing = ""
        with self.nonce_lock:
            self.now_playing_nonce += 1

    def register_thread(self, thread: threading.Thread) -> bool:
        with self.thread_lock:
            if self.current_thread and self.current_thread.is_alive():
                return False
            self.current_thread = thread
            return True

    def join_thread(self, timeout: float = 2.0):
        with self.thread_lock:
            thread = self.current_thread
        if thread and thread.is_alive():
            thread.join(timeout=timeout)

    def set_proc(self, name: str, proc: Optional[subprocess.Popen]):
        with self.procs_lock:
            self.current_procs[name] = proc

    def get_proc(self, name: str) -> Optional[subprocess.Popen]:
        with self.procs_lock:
            return self.current_procs.get(name)

    def terminate_processes(self):
        with self.procs_lock:
            procs = dict(self.current_procs)

        for name, proc in procs.items():
            if proc is None:
                continue
            try:
                proc.terminate()
                logging.info("Sent terminate to %s (pid=%d)", name, proc.pid)
            except Exception as e:
                logging.warning("Failed to terminate %s: %s", name, e)

        time.sleep(0.3)

        for name, proc in procs.items():
            if proc is None:
                continue
            try:
                if proc.poll() is None:
                    proc.kill()
                    logging.info("Sent kill to %s (pid=%d)", name, proc.pid)
            except Exception as e:
                logging.warning("Failed to kill %s: %s", name, e)

        with self.procs_lock:
            for key in self.current_procs:
                self.current_procs[key] = None

    def cache_lines(self, path: str, mtime: float, size: int, lines: List[str]):
        with self.cache_lock:
            self.lines_cache[path] = (mtime, size, lines)

    def get_cached_lines(self, path: str, mtime: float, size: int) -> Optional[List[str]]:
        with self.cache_lock:
            cached = self.lines_cache.get(path)
            if cached and cached[0] == mtime and cached[1] == size:
                return cached[2]
            return None


_state = AppState()


# ==================== File Operations ====================
def _cache_key_for_file(file_obj) -> Optional[Tuple[str, float, int]]:
    if file_obj is None:
        return None
    path = getattr(file_obj, "name", None)
    if not path or not os.path.exists(path):
        return None
    try:
        st = os.stat(path)
        return (path, st.st_mtime, st.st_size)
    except OSError:
        return None


def _get_lines_cached(file_obj) -> List[str]:
    key = _cache_key_for_file(file_obj)
    if key is None:
        return []

    path, mtime, size = key
    cached = _state.get_cached_lines(path, mtime, size)
    if cached is not None:
        return cached

    try:
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        _state.cache_lines(path, mtime, size, lines)
        return lines
    except UnicodeDecodeError:
        logging.error("File %s is not valid UTF-8", path)
        return []
    except OSError as e:
        logging.error("Failed to read file %s: %s", path, e)
        return []


# ==================== Chunk Management ====================
def get_chunks(file_path, chunk_size) -> Tuple[str, List[str]]:
    if file_path is None or chunk_size is None:
        return "Total lines: 0", []

    try:
        chunk_size = max(1, int(chunk_size))
    except (ValueError, TypeError):
        chunk_size = 1

    lines = _get_lines_cached(file_path)
    total = len(lines)
    if total == 0:
        return "Total lines: 0", []

    n_chunks = (total + chunk_size - 1) // chunk_size
    choices = []
    for i in range(n_chunks):
        start = i * chunk_size + 1
        end = min((i + 1) * chunk_size, total)
        choices.append(f"Chunk {i+1}: Line {start} to {end}")

    return f"Total lines: {total}", choices


def show_chunk(file_path, chunk_choice) -> str:
    if file_path is None or not chunk_choice:
        return ""

    lines = _get_lines_cached(file_path)
    parts = chunk_choice.split(": Line ")
    if len(parts) < 2:
        return ""

    try:
        line_range = parts[1].strip()
        start_s, end_s = line_range.split(" to ")
        start, end = int(start_s), int(end_s)
    except (ValueError, IndexError):
        return ""

    start = max(1, start)
    end = min(len(lines), end)
    if start > end:
        return ""

    return "".join(lines[start - 1:end])


# ==================== Text Processing ====================
def _preprocess_text(text: str) -> str:
    """
    预处理文本：
    1. 跳过 ** 开头的行（Markdown 列表项）
    2. 移除行内的 **加粗** 标记（保留文本内容）
    3. 移除行内 ** 到行尾的内容（注释/标记）
    """
    lines = text.split('\n')
    filtered_lines = []
    for line in lines:
        stripped = line.strip()
        # 跳过 ** 开头的整行（Markdown 列表项）
        if stripped.startswith('**'):
            continue
        # 移除行内的 **加粗** 标记：要求 ** 后紧跟非空白字符
        line = re.sub(r'(?<!\*)\*\*([^\s*].*?[^\s*])\*\*(?!\*)', r'\1', line)
        # 移除行内 ** 到行尾的内容（注释/标记）
        idx = line.find('** ')
        if idx != -1:
            line = line[:idx]
        filtered_lines.append(line)
    return '\n'.join(filtered_lines)


def _split_into_sentences(text: str) -> List[str]:
    """
    智能句子分割：
    1. 双引号内的内容作为整体，不分割
    2. 引号外的内容按句子边界分割
    """
    text = text.strip()
    if not text:
        return []

    result = []
    i = 0
    current = ""

    while i < len(text):
        if text[i] == '"':
            # 先处理引号前的文本
            if current.strip():
                parts = re.split(r'(?<=[\.\?\!]\s)', current)
                for p in parts:
                    p = p.strip()
                    if p:
                        result.append(p)
                current = ""

            # 找到引号结束位置
            end_quote = text.find('"', i + 1)
            if end_quote == -1:
                end_quote = len(text)

            # 提取引号内容（不包括引号本身）
            quote_content = text[i+1:end_quote]
            if quote_content.strip():
                result.append(quote_content.strip())

            i = end_quote + 1
        else:
            current += text[i]
            i += 1

    # 处理最后剩余的文本
    if current.strip():
        parts = re.split(r'(?<=[\.\?\!]\s)', current)
        for p in parts:
            p = p.strip()
            if p:
                result.append(p)

    return [s for s in result if s]


def _split_text_into_chunks(text: str, max_chars: int = PIPER_MAX_CHARS) -> List[str]:
    """
    将文本分块，优先按句子边界，引号内不分割
    """
    text = text.strip()
    if not text:
        return []

    # 预处理
    text = _preprocess_text(text)

    # 按引号感知分割
    sentences = _split_into_sentences(text)

    chunks = []
    cur = ""

    for s in sentences:
        s = s.strip()
        if not s:
            continue

        if len(cur) + len(s) + 1 <= max_chars:
            cur = (cur + " " + s).strip() if cur else s
        else:
            if cur:
                chunks.append(cur)
            if len(s) > max_chars:
                for i in range(0, len(s), max_chars):
                    chunk = s[i:i + max_chars].strip()
                    if chunk:
                        chunks.append(chunk)
                cur = ""
            else:
                cur = s

    if cur:
        chunks.append(cur)

    if not chunks:
        for i in range(0, len(text), max_chars):
            chunk = text[i:i + max_chars].strip()
            if chunk:
                chunks.append(chunk)

    return [c for c in chunks if c]


# ==================== TTS Engine ====================
def _run_piper_to_paplay(text: str, rate: str = '22050'):
    if not text or _state.is_stopped():
        return

    piper_cmd = [PIPER_BIN, '--model', PIPER_MODEL, '--output-raw']
    paplay_cmd = ['paplay', '--rate', rate, '--format', 's16le', '--channels', '1', '--raw']

    piper_proc = None
    paplay_proc = None

    try:
        piper_proc = subprocess.Popen(
            piper_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        _state.set_proc('piper', piper_proc)
        #logging.info("Started piper (pid=%d)", piper_proc.pid)
    except FileNotFoundError:
        logging.error("Piper binary not found at %s", PIPER_BIN)
        return
    except OSError as e:
        logging.error("Failed to start piper: %s", e)
        return

    try:
        paplay_proc = subprocess.Popen(
            paplay_cmd,
            stdin=piper_proc.stdout
        )
        _state.set_proc('paplay', paplay_proc)
        #logging.info("Started paplay (pid=%d)", paplay_proc.pid)
    except FileNotFoundError:
        logging.error("paplay not found, please install pulseaudio-utils")
        _state.terminate_processes()
        return
    except OSError as e:
        logging.error("Failed to start paplay: %s", e)
        _state.terminate_processes()
        return

    try:
        with _state.procs_lock:
            if _state.is_stopped():
                _state.terminate_processes()
                return
            piper_proc.stdin.write(text.encode('utf-8'))
            piper_proc.stdin.close()
    except (BrokenPipeError, OSError) as e:
        logging.warning("Failed to write to piper stdin: %s", e)
        _state.terminate_processes()
        return

    try:
        while not _state.is_stopped():
            pap = _state.get_proc('paplay')
            if pap is None:
                break
            ret = pap.poll()
            if ret is not None:
                break
            time.sleep(0.1)
    finally:
        _state.terminate_processes()


def _tts_worker(text: str):
    """
    TTS 后台工作线程
    逐句播放，引号内作为整体
    """
    try:
        # 预处理 + 分割
        text = _preprocess_text(text)
        sentences = _split_into_sentences(text)

        logging.info("Text split into %d sentences", len(sentences))

        for i, sentence in enumerate(sentences):
            if _state.is_stopped():
                logging.info("Stopping before sentence %d", i)
                break

            sentence = sentence.strip()
            if not sentence:
                continue

            # 如果句子太长，进一步分块
            if len(sentence) > PIPER_MAX_CHARS:
                sub_chunks = []
                cur = ""
                sub_sentences = re.split(r'(?<=[\.\?\!]\s)', sentence)
                for s in sub_sentences:
                    s = s.strip()
                    if not s:
                        continue
                    if len(cur) + len(s) + 1 <= PIPER_MAX_CHARS:
                        cur = (cur + " " + s).strip() if cur else s
                    else:
                        if cur:
                            sub_chunks.append(cur)
                        cur = s
                if cur:
                    sub_chunks.append(cur)

                for j, sub in enumerate(sub_chunks):
                    if _state.is_stopped():
                        break
                    _state.set_now_playing(sub)
                    logging.info(
                        "Sentence %d/%d sub-chunk %d/%d (%d chars): %s",
                        i + 1, len(sentences), j + 1, len(sub_chunks), len(sub),
                        sub[:50] + "..." if len(sub) > 50 else sub
                    )
                    time.sleep(0.1)
                    _run_piper_to_paplay(sub)
                    time.sleep(0.05)
            else:
                # 正常播放
                _state.set_now_playing(sentence)
                logging.info(
                    "Sentence %d/%d (%d chars): %s",
                    i + 1, len(sentences), len(sentence),
                    sentence[:50] + "..." if len(sentence) > 50 else sentence
                )
                time.sleep(0.1)
                _run_piper_to_paplay(sentence)
                time.sleep(0.05)
    except Exception:
        logging.exception("Error in TTS worker")
    finally:
        _state.terminate_processes()
        _state.clear_now_playing()
        logging.info("TTS worker finished")


# ==================== UI Handlers ====================
def stop_tts():
    logging.info("Stop requested")
    _state.request_stop()
    _state.terminate_processes()
    _state.join_thread(timeout=2.0)
    _state.clear_now_playing()
    return _state.get_now_playing()


def read_english_start(file_path, chunk_select, chunk_size) -> Tuple[str, str]:
    stop_tts()
    _state.reset_stop()

    if file_path is None or not chunk_select:
        return "", ""

    lines = _get_lines_cached(file_path)
    parts = chunk_select.split(": Line ")
    if len(parts) < 2:
        return "", ""

    try:
        line_range = parts[1].strip()
        start_s, end_s = line_range.split(" to ")
        start, end = int(start_s), int(end_s)
    except (ValueError, IndexError):
        return "", ""

    start = max(1, start)
    end = min(len(lines), end)
    if start > end:
        return "", ""

    current_text = "".join(lines[start - 1:end])

    worker = threading.Thread(target=_tts_worker, args=(current_text,), daemon=False)
    if not _state.register_thread(worker):
        logging.warning("Previous TTS thread still running")
        return current_text, _state.get_now_playing()

    logging.info("Starting TTS thread for %d chars", len(current_text))
    worker.start()

    return current_text, _state.get_now_playing()


def get_now_playing() -> str:
    return _state.get_now_playing()


# ==================== Gradio 5 UI ====================
with gr.Blocks() as app:
    gr.Markdown("# Voice Assistant App (Gradio 5)")

    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="Upload File")
            total_lines = gr.Textbox(label="", lines=1, interactive=False)
            chunk_size_input = gr.Number(
                label="Chunk Size (lines per chunk)",
                value=50,
                precision=0
            )
            chunk_select = gr.Radio(label="Select Chunk", choices=[])

        with gr.Column():
            text_output = gr.Textbox(
                label="File Content",
                lines=10,
                elem_id="file_content_textbox",
                autoscroll=False
            )
            now_playing = gr.Textbox(
                label="Now Playing",
                lines=3,
                interactive=False
            )

    with gr.Row():
        read_button = gr.Button("Read English", variant="primary")
        stop_button = gr.Button("Stop", variant="stop")

    # Gradio 5 Timer
    timer = gr.Timer(value=0.1, active=True)
    timer.tick(fn=get_now_playing, outputs=[now_playing])

    # Event bindings
    def on_input_change(file_path, chunk_size):
        total, choices = get_chunks(file_path, chunk_size)
        return total, gr.update(choices=choices, value=choices[0] if choices else "")

    file_input.change(
        fn=on_input_change,
        inputs=[file_input, chunk_size_input],
        outputs=[total_lines, chunk_select]
    )
    chunk_size_input.change(
        fn=on_input_change,
        inputs=[file_input, chunk_size_input],
        outputs=[total_lines, chunk_select]
    )

    chunk_select.change(
        fn=show_chunk,
        inputs=[file_input, chunk_select],
        outputs=text_output,
        js="""
        () => {
            setTimeout(function() {
                var textareas = document.querySelectorAll('textarea');
                for (var i = 0; i < textareas.length; i++) {
                    var ta = textareas[i];
                    var label = ta.closest('[class*="block"]');
                    if (label && label.textContent.includes('File Content')) {
                        ta.scrollTop = 0;
                        break;
                    }
                }
            }, 100);
            return [];
        }
        """
    )

    read_button.click(
        fn=read_english_start,
        inputs=[file_input, chunk_select, chunk_size_input],
        outputs=[text_output, now_playing]
    )
    stop_button.click(
        fn=stop_tts,
        inputs=[],
        outputs=[now_playing]
    )

    app.queue()


if __name__ == "__main__":
    app.launch()
