import json
from .prompt_io import digest, dump
import unicodedata
from pathlib import Path

CATALOG = json.loads(
    Path(__file__).with_name("catalog.json").read_text(encoding="utf8")
)
SPLITS = ("train", "validation", "test")
CASES = """林夏 周宁 白羽 杭州 湖畔书屋 画册 插画展 布展
吴迪 苏青 许晴 南京 梅园剧场 节目单 朗诵会 排练
姚远 唐溪 陆遥 成都 河湾公园 地图 观鸟活动 踩点
宋雨 彭小舟 罗岚 厦门 沙滩驿站 记录表 净滩活动 签到
余洋 安娜 丁远 苏州 石巷茶室 茶单 品茶会 布置
张可 刘路 高文 西安 城南展厅 海报 摄影展 调光
何舟 郑茵 陈朵 武汉 江边礼堂 邀请函 音乐会 试音
江楠 方锐 黄鹂 宁波 东港会堂 讲义 读书会 备课
俞洁 董昊 顾婉 长沙 青竹工坊 图纸 木工课 备料
孙桐 邱南 冯玉 济南 泉畔花园 贴纸 植物导览 勘察
施雨 邹慧 秦安 青岛 海滨广场 号码牌 风筝赛 报到
邓晨 孟言 金可 昆明 山茶社区 明信片 义卖会 核价""".splitlines()


def scene(s):
    return (
        *CASES[s].split(),
        [41, 54, 49, 38, 53, 46, 55, 45, 52, 39, 47, 56][s],
        [12, 21, 14, 17, 20, 11, 22, 18, 16, 15, 13, 19][s],
        8 + s % 7,
    )



def key(q):
    return " ".join(unicodedata.normalize("NFKC", q).casefold().split())


def label(s):
    return 0 if s < 8 else 1 if s < 10 else 2


def dialogue(parts):
    return [
        {"role": "assistant" if i % 2 else "user", "content": s}
        for i, s in enumerate(parts)
    ]


class Deck:
    def __init__(self, s):
        self.s = s
        self.rows = []
        self.split = SPLITS[label(s)]
        self.group = f"scene-{s:02d}"

    def __call__(
        self,
        num,
        tags,
        q,
        reply,
        exact=False,
        *,
        history=(),
        plan=None,
        level=2,
        case=None,
        rule=None,
    ):
        skills = list(map(int, tags.split()))
        assert len(set(skills)) == len(skills)
        assert len(history) % 2 == 0 and all(
            isinstance(x, str) and x.strip() for x in (*history, q, reply)
        ), (num, q, reply)
        module = f"D{num:02d}"
        names = [CATALOG[str(num)]["skills"][i - 1] for i in skills]
        messages = dialogue([*history, q])
        identifier = digest(dump(messages).encode())[:20]
        self.rows.append(
            {
                "task_id": identifier,
                "split": self.split,
                "module": module,
                "group_id": self.group,
                "skills": skills,
                "intent": names,
                "context": messages[:-1],
                "input": q,
                "plan": plan or [],
                "constraints": rule
                or (
                    "按题面逐字符匹配，不添解释"
                    if exact
                    else "保留给定事实，遵守题面要求，不补造缺失信息"
                ),
                "expected_output": reply,
                "validator": "exact" if exact else "review",
                "difficulty": level,
                "case": case or ("多轮" if history else "情境题"),
            }
        )
