"""LLM 与路径配置。优先读取环境变量，避免将密钥写入版本库。"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


def get_llm_config() -> dict:
    return {
        "model": os.getenv("OPENAI_MODEL", "gpt-5"),
        "base_url": os.getenv("OPENAI_BASE_URL", "https://xh.v1api.cc/v1").rstrip("/"),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
    }


def openai_timeout_seconds() -> float:
    """Chat Completions 等请求的总超时（秒），含连接与读响应；过短易 APITimeoutError。"""
    raw = os.getenv("OPENAI_TIMEOUT", "120")
    try:
        v = float(raw)
    except ValueError:
        v = 120.0
    return max(30.0, min(v, 600.0))


def openai_sdk_max_retries() -> int:
    """OpenAI 官方客户端对连接类错误的自动重试次数（单次 create 内）。"""
    try:
        n = int(os.getenv("OPENAI_SDK_MAX_RETRIES", "2"))
    except ValueError:
        n = 2
    return max(0, min(n, 8))


def openai_connect_retry_rounds() -> int:
    """整次请求外层重试轮数（每次新建客户端，用于 WinError 10054 / SSL EOF 等瞬时断连）。"""
    try:
        n = int(os.getenv("OPENAI_CONNECT_RETRIES", "4"))
    except ValueError:
        n = 4
    return max(1, min(n, 12))


STANDARDS_BLOCK = """编制与分析遵循下列标准及规范：
1、国家发展改革委员会（发改能源〔2004〕865号）《全国风能资源评价技术规定》；
2、《陆上风电场工程可行性研究报告编制规程》NB/T 31105-2016（NB 31105-2016）；
3、《风电场风能资源测量方法》GB/T 18709-2002；
4、《风电场风能资源评估方法》GB/T 18710-2002；
5、《风力发电机组设计要求》IEC 61400-1:2019；
6、《风力发电场设计规范》GB 51096-2015；
7、《风电场工程风能资源测量与评估技术规范》NB/T 31147-2018。"""


def find_mast_excel() -> Path:
    for p in ROOT.iterdir():
        if p.suffix.lower() == ".xlsx" and not p.name.startswith("~$"):
            if "EEE2104" in p.name or "测风" in p.name:
                return p
    for p in ROOT.iterdir():
        if p.suffix.lower() == ".xlsx" and not p.name.startswith("~$"):
            return p
    raise FileNotFoundError("未在工程根目录找到测风塔 xlsx 文件")
