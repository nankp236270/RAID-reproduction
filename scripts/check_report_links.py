"""扫描 Markdown 中的相对路径引用（反引号内的 path 与图片/链接目标），验证文件是否存在。

用法: python scripts/check_report_links.py reports/总报告_RAID复现.md [更多文件...]
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREFIX = ("reports/", "experiments/", "docs/", "src/", "tests/", "scripts/", "configs/", "official/", "logs/", "cache/", "data/")


def candidates(text):
    for m in re.finditer(r"`([^`\n]+)`", text):
        yield m.group(1)
    for m in re.finditer(r"\]\(([^)\s]+)\)", text):
        yield m.group(1)


def main(files):
    bad = 0
    for f in files:
        text = Path(f).read_text(encoding="utf-8")
        for c in sorted(set(candidates(text))):
            c = c.strip().rstrip("，。；,;")
            if not c.startswith(PREFIX) or any(ch in c for ch in "*{}<>|$ "):
                continue
            if "..." in c:
                continue
            if not (ROOT / c).exists():
                print(f"MISSING in {f}: {c}")
                bad += 1
    print(f"检查完成，缺失 {bad} 处")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
