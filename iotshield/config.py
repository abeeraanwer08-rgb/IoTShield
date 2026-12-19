"""Project-wide constants: feature schema, label mapping, paths and seeds."""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DEMO_DIR = DATA_DIR / "demo"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "docs" / "figures"
LOG_DB = ROOT / "logs" / "predictions.db"

SAMPLE_PATH = PROCESSED_DIR / "ciciot2023_sample150k.parquet"
SPLITS_PATH = PROCESSED_DIR / "splits.npz"
HOLDOUT_PATH = DEMO_DIR / "holdout_traffic.csv"
REGISTRY_PATH = MODELS_DIR / "registry.json"

# Public mirror of the original 46-feature CICIoT2023 release (merged CSVs, split
# into train/validation/test by a Kaggle uploader). It holds 7,845,673 rows, about
# 16.8 % of the 46.7M-record release; its class mix is in data/README.md.
MIRROR_URL = (
    "https://huggingface.co/datasets/bhoomig0630/ciciot2023/resolve/main/archive%20(1).zip"
)
MIRROR_FILE = RAW_DIR / "ciciot2023_mirror.zip"

# --------------------------------------------------------------------------- schema
# The 46 numeric flow features of CICIoT2023, in the order of the released CSVs.
# ("Magnitue" is spelled as in the dataset.)
FEATURES: list[str] = [
    "flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate", "Srate",
    "Drate", "fin_flag_number", "syn_flag_number", "rst_flag_number",
    "psh_flag_number", "ack_flag_number", "ece_flag_number", "cwr_flag_number",
    "ack_count", "syn_count", "fin_count", "urg_count", "rst_count", "HTTP", "HTTPS",
    "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IPv",
    "LLC", "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number",
    "Magnitue", "Radius", "Covariance", "Variance", "Weight",
]
LABEL_COL = "label"          # original 34-way label (33 attacks + benign)
GROUP_COL = "group"          # 8-way label
BINARY_COL = "is_malicious"  # 0 = benign, 1 = malicious

BENIGN = "Benign"
CLASSES_8: list[str] = [
    "Benign", "DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai",
]
CLASSES_2: list[str] = ["Benign", "Malicious"]

# 33 attacks + benign -> 8 groups (as defined in the CICIoT2023 paper).
_GROUPS: dict[str, list[str]] = {
    "Benign": ["BenignTraffic"],
    "DDoS": [
        "DDoS-ACK_Fragmentation", "DDoS-UDP_Flood", "DDoS-SlowLoris", "DDoS-ICMP_Flood",
        "DDoS-RSTFINFlood", "DDoS-PSHACK_Flood", "DDoS-HTTP_Flood",
        "DDoS-UDP_Fragmentation", "DDoS-ICMP_Fragmentation", "DDoS-TCP_Flood",
        "DDoS-SYN_Flood", "DDoS-SynonymousIP_Flood",
    ],
    "DoS": ["DoS-TCP_Flood", "DoS-HTTP_Flood", "DoS-SYN_Flood", "DoS-UDP_Flood"],
    "Recon": [
        "Recon-PingSweep", "Recon-OSScan", "VulnerabilityScan", "Recon-PortScan",
        "Recon-HostDiscovery",
    ],
    "Web": [
        "SqlInjection", "CommandInjection", "Backdoor_Malware", "Uploading_Attack",
        "XSS", "BrowserHijacking",
    ],
    "BruteForce": ["DictionaryBruteForce"],
    "Spoofing": ["DNS_Spoofing", "MITM-ArpSpoofing"],
    "Mirai": ["Mirai-greeth_flood", "Mirai-greip_flood", "Mirai-udpplain"],
}
LABEL_TO_GROUP: dict[str, str] = {lab: g for g, labs in _GROUPS.items() for lab in labs}
# Case-insensitive lookup so that spellings such as "DDOS-PSHACK_FLOOD" also map.
LABEL_TO_GROUP_CI: dict[str, str] = {k.lower(): v for k, v in LABEL_TO_GROUP.items()}

# --------------------------------------------------------------------------- experiment
SAMPLE_SIZE = 150_000
SUBTYPE_FLOOR = 500          # every one of the 34 labels gets at least this many rows (if available)
SEEDS: list[int] = [0, 1, 2, 3, 4]
TEST_SIZE = 0.20
FEATURE_SET_SIZES: list[int | None] = [None, 20, 15, 10]   # None = all 46 features
MI_SAMPLE = 30_000           # rows used to estimate mutual information per split

# Edge budget used for the "pitch" check and for picking the default model.
EDGE_MAX_SIZE_KB = 100.0
EDGE_MAX_LATENCY_MS = 1.0
