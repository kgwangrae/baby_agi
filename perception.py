from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from config import apply_model_cache_policy
from model_loading import VLM_MODEL_PATH, resolve_visual_model_path
from technical_log import log

apply_model_cache_policy()

if TYPE_CHECKING:
    from PIL import Image

from tools import remove_forbidden_han


class VisualObserver:
    MAX_TOKENS = 150
    VLM_TEMPERATURE = 0.55
    REPETITION_PENALTY = 1.2
    DEFAULT_SCALE_FACTOR = 0.8
    TEMP_IMAGE_PATH = Path("ai_eye_current_view.jpg")
    SCREEN_UNAVAILABLE_SUMMARY = "[I cannot see the screen right now. The display may be locked or unavailable.]"
    NO_TEXT_SUMMARY = "[I can see the screen image, but I cannot summarize it right now.]"
    UNSAFE_SUMMARY = "[I can see the screen image, but I cannot summarize it safely right now.]"
    UNAVAILABLE_SUMMARIES = (SCREEN_UNAVAILABLE_SUMMARY, NO_TEXT_SUMMARY, UNSAFE_SUMMARY)

    def __init__(self, model_path: str | None = None, *, enabled: bool = True) -> None:
        self.model_path = model_path or VLM_MODEL_PATH
        self.ocr_only = False
        self.enabled = enabled
        self.available = True
        self.last_summary: str | None = None
        self.model = None
        self.processor = None
        self._last_capture_error: str | None = None
        self._model_initialized = False

    def _load_model(self) -> None:
        if self._model_initialized:
            return
        # 화면 관찰을 끈 재시작과 수면 중에는 시각 패키지·모델이 필요하지 않다.
        self._model_initialized = True
        try:
            # CUDA DLL 등 모델 패키지의 import 오류도 OCR 대체 경로에서 처리한다.
            from mlx_vlm import load

            self.model, self.processor = load(resolve_visual_model_path(self.model_path))
            self.available = True
        except Exception as error:
            self.available = False
            log.warning("시각 모델을 불러오지 못해 OCR로 전환합니다.", exc_info=True)

    def set_ocr_only(self, selected: bool) -> None:
        # 화면 관찰 권한을 건드리지 않고 다음 관찰부터 적용한다.
        if selected != self.ocr_only:
            self.ocr_only = selected
            self._release_model()

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False
        self._release_model()

    def _release_model(self) -> None:
        self._model_initialized = False
        if self.model is None and self.processor is None:
            return
        # 수면 중에는 그대로 두고, 관찰이나 시각 모델을 끄면 큰 추론 모델에 자리를 돌려준다.
        self.model = self.processor = None
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except (ImportError, AttributeError, RuntimeError) as error:
            print(f"[System] 시각 모델 캐시를 비우지 못했습니다. {error}")

    def capture_display(self, scale_factor: float = DEFAULT_SCALE_FACTOR) -> list[str]:
        if not self.enabled:
            return []

        try:
            # Windows 다중 모니터의 DPI 설정을 위해 mss를 먼저 불러온다.
            import mss
            import pyautogui
            from PIL import Image

            mouse_x, mouse_y = pyautogui.position()
            with mss.MSS() as screen_capture:
                monitor = self._select_monitor(screen_capture.monitors, mouse_x, mouse_y)
                if monitor is None:
                    self._log_capture_error("no active display monitor")
                    return []
                screen_image = screen_capture.grab(monitor)

            image = Image.frombytes(
                "RGB",
                (screen_image.width, screen_image.height),
                screen_image.bgra,
                "raw",
                "BGRX",
            )
            resized_image = self._resize_image(image, scale_factor)
            resized_image.save(self.TEMP_IMAGE_PATH, quality=90)
        except Exception as error:
            self._log_capture_error(str(error))
            return []

        self._last_capture_error = None
        return [str(self.TEMP_IMAGE_PATH)]

    def generate_summary(self, img_paths: list[str], verbose: bool = False) -> str:
        if not self.enabled:
            return ""
        if not img_paths:
            return self.SCREEN_UNAVAILABLE_SUMMARY
        if self.ocr_only:
            return self._ocr_fallback_summary(img_paths)
        self._load_model()
        if not self.available or self.model is None or self.processor is None:
            return self._ocr_fallback_summary(img_paths)

        messages = [
            {"role": "system", "content": "You observe the visible screen and summarize the visible context."},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": self._build_visual_prompt()},
                ],
            },
        ]
        try:
            from mlx_vlm import generate

            formatted_prompt = self.processor.apply_chat_template(
                conversation=messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            observer_prompt = formatted_prompt.replace("assistant", "observer")

            output = generate(
                self.model,
                self.processor,
                observer_prompt,
                image=img_paths,
                max_tokens=self.MAX_TOKENS,
                temperature=self.VLM_TEMPERATURE,
                repetition_penalty=self.REPETITION_PENALTY,
                verbose=verbose,
            )
        except Exception as error:
            log.warning("화면 요약 실패로 OCR을 사용합니다.", exc_info=True)
            return self._ocr_fallback_summary(img_paths)

        summary = remove_forbidden_han(output.text).strip()
        self.last_summary = summary
        return summary or self.UNSAFE_SUMMARY

    def run_standalone_loop(self, interval_sec: int = 30) -> None:
        try:
            while True:
                img_paths = self.capture_display()
                summary = self.generate_summary(img_paths)

                timestamp = time.strftime("%H:%M:%S")
                self.last_summary = f"[Model / {timestamp}] {summary}"
                print(self.last_summary)

                time.sleep(interval_sec)

        except KeyboardInterrupt:
            print("\n[System] Observation loop terminated.")

    @staticmethod
    def get_pref_lang() -> list[str]:
        return ["ko-KR", "en-US"]

    @staticmethod
    def _select_monitor(monitors: list[dict], mouse_x: int, mouse_y: int) -> dict | None:
        active_monitors = monitors[1:] if len(monitors) > 1 else []
        if not active_monitors:
            return None

        selected_monitor = active_monitors[0]
        for monitor in active_monitors:
            in_horizontal_range = monitor["left"] <= mouse_x < monitor["left"] + monitor["width"]
            in_vertical_range = monitor["top"] <= mouse_y < monitor["top"] + monitor["height"]
            if in_horizontal_range and in_vertical_range:
                selected_monitor = monitor
                break
        return selected_monitor

    def _log_capture_error(self, message: str) -> None:
        if message == self._last_capture_error:
            return
        self._last_capture_error = message
        print(f"[System] Screen capture unavailable: {message}")

    @staticmethod
    def _resize_image(image: Image.Image, scale_factor: float) -> Image.Image:
        from PIL import Image

        width = int(image.width * scale_factor)
        height = int(image.height * scale_factor)
        return image.resize((width, height), Image.Resampling.LANCZOS)

    @staticmethod
    def _get_screen_text(img_paths: list[str]) -> list[str]:
        extracted_texts = []
        for img_path in img_paths:
            try:
                if sys.platform == "darwin":
                    from ocrmac import ocrmac

                    annotations = ocrmac.OCR(
                        img_path,
                        recognition_level="accurate",
                        language_preference=VisualObserver.get_pref_lang(),
                    ).recognize()
                    extracted_texts.append(" ".join(annotation[0] for annotation in annotations if annotation[0]))

                elif sys.platform == "win32":
                    from PIL import Image
                    import winocr
                    from winrt.windows.globalization import Language
                    from winrt.windows.media.ocr import OcrEngine

                    # Windows의 OCR 언어 기능은 별도 설치되므로, 지원하는 언어만 선택한다.
                    lang = next(
                        (tag for tag in VisualObserver.get_pref_lang()
                         if OcrEngine.is_language_supported(Language(tag))),
                        None,
                    )
                    if lang is None:
                        raise RuntimeError("Install Korean or English OCR in Windows language settings.")
                    with Image.open(img_path) as img:
                        # Windows OCR의 최대 이미지 크기에 맞춰 필요한 경우에만 축소한다.
                        limit = OcrEngine.max_image_dimension
                        img.thumbnail((limit, limit), Image.Resampling.LANCZOS)
                        result = winocr.recognize_pil_sync(img, lang)
                    extracted_texts.append(result["text"])

            except Exception as error:
                log.warning("OCR 실패", exc_info=True)
                extracted_texts.append("")
        return extracted_texts

    def _ocr_fallback_summary(self, img_paths: list[str]) -> str:
        screen_texts = [text for text in self._get_screen_text(img_paths) if text]
        if not screen_texts:
            return self.NO_TEXT_SUMMARY
        joined_text = remove_forbidden_han(" ".join(screen_texts)).strip()
        if not joined_text:
            return self.UNSAFE_SUMMARY
        source = "OCR" if self.ocr_only else "OCR fallback"
        return f"[{source}] Visible text: {joined_text[:500]}"

    def _build_visual_prompt(self) -> str:
        return (
            "Briefly summarize the main activity on the screen in 2 sentences. "
            "Do not quote or include chat logs between Baby and the user. "
            "Describe the active application and general visual context only. "
            "Use only Korean or English. Never use Chinese characters, words, or sentences. "
            "Use Korean if the visible context is mostly Korean. "
            "Use English if the visible context is mostly English. "
            f"Allowed locales: {self.get_pref_lang()}."
        )
