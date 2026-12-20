"""대화·기억을 저장하는 활동 기록과 별개로 실행 오류와 경고를 남긴다."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys

log = logging.getLogger("baby")
log.addHandler(logging.NullHandler())
LOG_PATH = Path("technical_logs/baby.log")


class _RedirectNotice(logging.Filter):
    def filter(self, record):
        # Baby는 분산 학습의 자식 프로세스 출력을 리디렉션하지 않는다.
        if record.levelno == logging.WARNING and record.getMessage() == "NOTE: Redirects are currently not supported in MacOs.":
            log.info("PyTorch · %s", record.getMessage())
            return False
        return True


def configure():
    """앱 시작 때 한 번 연결한다. 로그 폴더를 쓸 수 없어도 터미널은 유지한다."""
    log.setLevel(logging.INFO)
    log.propagate = False
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    log.addHandler(console)
    try:
        LOG_PATH.parent.mkdir(exist_ok=True)
        output = RotatingFileHandler(LOG_PATH, maxBytes=2 * 1024**2, backupCount=3, encoding="utf-8")
    except OSError:
        log.exception("기술 로그를 열지 못했습니다. %s", LOG_PATH)
        return
    output.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    log.addHandler(output)
    logging.captureWarnings(True)
    logging.getLogger("py.warnings").addHandler(output)
    logging.getLogger("py.warnings").addHandler(console)
    if sys.platform == "darwin":
        logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").addFilter(_RedirectNotice())
