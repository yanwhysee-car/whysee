"""Catalog retrieval for customers with no order history. No query goes to a remote API."""
from collections import namedtuple
from hashlib import sha256
import os
from pathlib import Path
import re
import tempfile
import urllib.request
import numpy as np

REPO = "Xenova/multilingual-e5-small"
REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
WEIGHT_HASH = "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"
MODEL_DIR = Path(os.getenv("WHYSEE_MODEL_CACHE", Path.home()/".cache"/"whysee-e5"))
VOCAB = (
    ("蛋糕纸托", "蛋糕纸杯|纸托|烘焙|纸杯蛋糕|烤蛋糕|cupcake|baking", r"CAKE (?:CASES?|CUPS?)|CUPCAKE CASES?"),
    ("烘焙模具", "烘焙|饼干模具|饼干|烤饼干|模具|cookie cutter", r"COOKIE CUTTERS?|CAKE MOULDS?|BAKING MOULDS?"),
    ("派对彩旗", "彩旗|布置|生日|派对|装饰|聚会|party|birthday", r"BUNTING|PARTY BANNER|PARTY FLAG"),
    ("纸杯", "纸杯|派对|聚会|生日|party cup|paper cup", r"PAPER CUPS?|PARTY CUPS?"),
    ("生日蜡烛", "生日蜡烛|生日|生日蛋糕|蛋糕蜡烛|庆生|birthday candle", r"BIRTHDAY CANDLES?|CAKE CANDLES?"),
    ("蜡烛与烛台", "烛台|蜡烛|烛光|家居|candles|candle holder", r"CANDLES?|TEA ?LIGHTS?"),
    ("马克杯与杯子", "杯子|马克杯|咖啡杯|喝咖啡|喝水|mug", r"\bMUGS?\b|COFFEE CUPS?"),
    ("便当盒", "便当盒|饭盒|午餐|带饭|野餐|lunch box|bento", r"LUNCH ?BOX(?:ES)?|LUNCH TIN"),
    ("保温便当袋", "便当袋|午餐|带饭|野餐|保温袋|lunch bag", r"LUNCH BAGS?|COOL BAGS?"),
    ("贺卡", "贺卡|生日卡|感谢卡|祝福卡|卡片|写祝福|greeting card", r"GREETINGS? CARDS?|BIRTHDAY CARDS?|THANK YOU CARDS?"),
    ("礼品包装", "礼物袋|包装纸|包礼物|包装礼物|gift wrap|gift bag", r"GIFT BAGS?|GIFT WRAP|WRAPPING PAPER|TISSUE PAPER"),
    ("餐巾纸", "餐巾纸|餐巾|桌面布置|聚餐|野餐|napkin", r"NAPKINS?"),
    ("相框", "相框|摆照片|装照片|合照|装合影|照片框|留住回忆|photo frame", r"PHOTO FRAMES?|PICTURE FRAMES?|PHOTOGRAPH FRAMES?"),
    ("收纳盒与罐子", "收纳|整理桌面|装杂物|储物|储存|收纳盒|罐子|storage", r"STORAGE|TRINKET BOX|\bJARS?\b"),
    ("文具", "文具|书写|写字|画画|彩铅|笔记本|手账|铅笔|圆珠笔|pencil|stationery", r"PENCILS?|\bPENS?\b|NOTE ?BOOKS?|ERASERS?"),
    ("雨伞", "雨伞|遮雨|下雨|umbrella", r"UMBRELLAS?"),
    ("圣诞装饰", "圣诞|christmas", r"CHRISTMAS|XMAS"),
    ("浇水壶", "浇水壶|给花浇水|浇花|watering can", r"WATERING CANS?"),
    ("园艺", "园艺|花园|种花|gardening", r"GARDEN|FLOWER POTS?"),
)
BASIC = {"想买","推荐","一个","一些","帮我","好看","礼物","东西","生日","蛋糕","家居","杯子","装饰","party","birthday","gift"}
Row = namedtuple("Row", "sku name label")

def catalog(data):
    rows = []
    for sku, name in zip(data["vocab"], data["names"]):
        name = name.strip()
        labels = tuple(label for label, _, pattern in VOCAB if re.search(pattern,name,re.I))
        rows.append(Row(sku, name, labels))
    return rows

def normalize(text):
    return re.sub(r"\s+"," ",text.strip()).lower()

def lexical(query, rows):
    q = normalize(query)
    positive = re.sub(r"(?:不要|不想要|排除|不含)[^，。；,;.!！？]*","",q)
    veto = [block for block in re.findall(r"(?:不要|不想要|排除|不含)([^，。；,;.!！？]*)",q) if block]
    boosts = {}
    excluded = set()
    for label, terms, _ in VOCAB:
        terms = [label, *terms.split("|")]
        checks = [t for t in terms if t.lower() in positive]
        boosts[label] = max((1 if t in BASIC else 2 for t in checks),default=0)
        if any(t.lower() in block for block in veto for t in terms if t not in BASIC and len(t)>1):
            excluded.add(label)
    tokens = set(re.findall(r"[a-z][a-z0-9]{2,}",positive)) - {"the","and","for","some","need","want","like","with","buy","something","looking","have"}
    scores, mask = [], []
    for row in rows:
        en = set(re.findall(r"[a-z][a-z0-9]{2,}",row.name.lower()))
        code = bool(re.search(r"(?<![0-9a-z])"+re.escape(row.sku.lower())+r"(?![0-9a-z])",positive))
        score = (8 if code else 0) + max((boosts[label] for label in row.label),default=0) + min(2,len(tokens&en))
        scores.append(score)
        mask.append(bool(excluded & set(row.label)))
    return np.asarray(scores,dtype=np.float32), np.asarray(mask,dtype=bool)

def _asset(file, dest, expected=None):
    if dest.exists(): return dest
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        temp = Path(f.name)
        try:
            with urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{file}?download=true",timeout=25) as u:
                h=sha256()
                size=0
                while block:=u.read(1024*1024):
                    size+=len(block)
                    if size>150*1024*1024: raise ValueError("model file too large")
                    f.write(block);h.update(block)
            if expected and h.hexdigest()!=expected: raise ValueError("unexpected model hash")
            f.close()
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
    return dest

class Semantic:
    def __init__(self, rows):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        tokenizer = _asset("tokenizer.json", MODEL_DIR/"tokenizer.json")
        weights = _asset("onnx/model_quantized.onnx", MODEL_DIR/"model.onnx", WEIGHT_HASH)
        self.tok = Tokenizer.from_file(str(tokenizer))
        self.tok.enable_truncation(max_length=72)
        self.tok.enable_padding(pad_id=1,pad_token="<pad>")
        cfg=ort.SessionOptions()
        cfg.intra_op_num_threads=2
        cfg.inter_op_num_threads=1
        self.model=ort.InferenceSession(str(weights),sess_options=cfg,providers=["CPUExecutionProvider"])
        self.input_names={i.name for i in self.model.get_inputs()}
        passages = ["passage: "+row.name+("；商品类别："+"、".join(row.label) if row.label else "") for row in rows]
        key=sha256((REVISION+"\n"+"\n".join(passages)).encode()).hexdigest()[:16]
        path=MODEL_DIR/f"catalog-{key}.npy"
        if path.exists():
            self.vectors=np.load(path,allow_pickle=False).astype(np.float32)
        else:
            self.vectors=np.vstack([self.encode(passages[k:k+48]) for k in range(0,len(passages),48)])
            with tempfile.NamedTemporaryFile(dir=MODEL_DIR,delete=False) as f:
                temp=Path(f.name)
                np.save(f,self.vectors.astype(np.float16),allow_pickle=False)
            temp.replace(path)

    def encode(self, text):
        enc=self.tok.encode_batch(text)
        feeds={"input_ids":np.asarray([e.ids for e in enc],dtype=np.int64),
               "attention_mask":np.asarray([e.attention_mask for e in enc],dtype=np.int64),
               "token_type_ids":np.asarray([e.type_ids for e in enc],dtype=np.int64)}
        y=self.model.run(None,{k:v for k,v in feeds.items() if k in self.input_names})[0]
        if y.ndim==3:
            active=feeds["attention_mask"][...,None]
            y=(y*active).sum(1)/np.maximum(1,active.sum(1))
        return (y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-9)).astype(np.float32)

    def similar(self, text):
        return self.vectors @ self.encode([f"query: {text}"])[0]

# Constrain explicit product types to the title evidence available in this catalog.
EXPLICIT = (
    (r"蛋糕纸托|纸杯蛋糕|烤蛋糕", r"CAKE (?:CASES?|CUPS?)|CUPCAKE CASES?"),
    (r"便当盒|饭盒|bento box", r"LUNCH ?BOX(?:ES)?|LUNCH TIN"),
    (r"彩旗|bunting", r"BUNTING|PARTY BANNER"),
    (r"浇水壶|浇花|watering can", r"^(?!.*(?:JIGSAW|FIGURINE|CHARM|KEY ?RING)).*WATERING CANS?"),
    (r"包装纸|gift wrap", r"GIFT WRAP|WRAPPING PAPER"),
    (r"礼物袋|装礼物的袋子|gift bag", r"GIFT BAGS?"),
    (r"相框|照片框|picture frame", r"PHOTO FRAMES?|PICTURE FRAMES?"),
    (r"笔记本电脑|平板电脑|手机整机|gaming laptop|(?:^|\s)laptop(?:\s|$)", r"\bLAPTOPS?\b(?!\s*(?:BAG|CASE|COVER|SLEEVE))|\bTABLET COMPUTER"),
    (r"防晒霜|防晒乳|sunscreen", r"SUNSCREEN|SUN ?BLOCK|SUN PROTECTION CREAM"),
)
def recommend(query, rows, semantic=None):
    base, exclude = lexical(query,rows)
    q=normalize(query)
    if len(q)<2 or not any(c.isalnum() for c in q):
        return [], [], None
    if re.search(r"^(你好+|随便|随便推荐|随便看看|推荐一下|不知道|test|hello)[。！!？?]*$",q):
        return [], [], None
    positive = re.sub(r"(?:不要|不想要|排除|不含)[^，。；,;.!！？]*","",q)
    explicit = [np.asarray([bool(re.search(pattern,row.name,re.I)) for row in rows])
                for word, pattern in EXPLICIT if re.search(word,positive)]
    if "生日" in positive and "圣诞" not in positive:
        exclude |= np.asarray([bool(re.search(r"CHRISTMAS|XMAS|YULETIDE",row.name,re.I)) for row in rows])
    if re.search(r"桌上|书桌|桌面",positive) and re.search(r"照片|合照|相框|合影",positive):
        exclude |= np.asarray([bool(re.search(r"WALL",row.name,re.I)) for row in rows])
    def top(scores, allowed, direct=False):
        result, used = [],set()
        order = np.argsort(-scores,kind="stable")
        if direct and explicit:
            # If two product types are mentioned, show the best match of each first.
            eligible = np.logical_or.reduce(explicit)
            allowed = allowed & eligible
            first = [next((int(i) for i in order if mask[i] and allowed[i] and not exclude[i]),None) for mask in explicit]
            order = [i for i in first if i is not None]+order.tolist()
        for i in order:
            row=rows[i]
            ident=row.name.casefold()
            if not allowed[i] or exclude[i] or not ident or ident in used:continue
            result.append(int(i))
            used.add(ident)
            if len(result)==3:break
        return result
    baseline = top(base,base>0)
    if semantic is None: return top(base,base>0,direct=True),baseline,None
    sims = semantic.similar(q)
    allowed = ((base>0) | (sims>=.875)) if not explicit else np.logical_or.reduce(explicit)
    scores=sims+.035*np.minimum(base,3)+.20*(base>=8)
    return top(scores,allowed,direct=True),baseline,sims
