"""颜色收拢（S-12，绘制层，研究分支，照草稿画时用）：每样东西一个底色加一档影子，皮肤全画面共用一套。先把柔光抹平（S-13）。

外形已经概括成大块了，颜色还跟着照片走：一条腿上四五种肤色，脸一套、手一套。画插画的人不这样：先认这是什么料，每种料调一个
底色、一档影子，画到哪里都用这一套。这里照这个次序来，全部只看每一片的颜色、大小、谁挨着谁和分界有多硬，不碰像素：

0. 抹平柔光（calmed，sk_flat）：扁平插画的影子都有一条清楚的边。天空、墙、脸颊上慢慢变的明暗没有边，照片上切成两片，那条边是凭空
   画出来的：并成一整块，用受光那一面的颜色。分界是真是软，量紧挨着它的两侧跳了多少（sketch._pried）。
1. 认料（stuffs）：一样东西里只差受光的几片是同一种料；口袋、花样、别的颜色各是各的料。各处的皮肤，色味和受光面的深浅差不多的
   合成同一种料，肤色明显不同的几个人各是各的；头发也这样。
2. 分档（tones）：一种料的各片按明度分成几档。大片照自己的明度归；挨着的两片照片上分得清，就尽量不归进同一档（两条腿不会并成一块），
   明暗不许颠倒。本来就匀的只用一档；分完还差得远的（白纸、灰影、黑字）多给一档。
3. 并块（joined）：同一样东西里挨着的、同一档的几片并成一大块，之后才重画轮廓（silhouette.py）：块大了，轮廓才概括得开。
4. 配色：一种料的一档是一个色样，颜色取照片的平均。色样太多就两种两种地并（settle），先并看不出来的，挨着的、一暖一冷的不轻易并，皮肤不动；
   再分色（sketch.set_apart）；做完摊回每一片（spread）。不走原来的配色（palette.py）：它按色系排颜色，块大了，色味一偏就很显眼。
5. 放大的窗口（脸）：和全图是同一种料的，直接用全图定好的色样（noted），不另配。
"""

from __future__ import annotations

import math
import re

import numpy as np

# ---- 认料 ----
_TINT, _TINT_SHARE, _HUE = 0.065, 0.45, 32.0  # 同一种料：色味差不到前者，或不到两边色味大的那个的 _TINT_SHARE；都有颜色时色相差不到 _HUE 度
_PLAIN = 0.05  # 色味不到这么多，算没有颜色
_EVEN, _LIGHTER = 0.66, 0.10  # 明度差到后者，色味才照上面的放宽；一样亮的只放宽到前者这么多倍（样张里，同一种料到 0.60，天空和海、脸和湿胳膊从 0.69 起）
_PURE, _DEEP = 0.09, 0.62  # 知道整样东西就是一种料的（皮肤、头发）：强光下发白、暗处发橙也还是它，色味放宽到前者；皮肤的影子不会暗过这么多倍，再暗的是嘴、眼睛
_RED, _RED_LIT, _REDDER = 0.40, 0.15, 0.005  # 皮肤越暗越红，但每暗一份，红（色味的 a）最多多出 _RED 份，越亮越不红，至少少掉 _RED_LIT 份；再红过 _REDDER 的是嘴唇
_TOOTH = (0.1, 0.1, 0.6)  # 皮肤里比最大的那片小得多（不到它的这么多倍）、亮得多（差到这么多）、又淡得多（色味不到它的这么多倍）的：是牙、眼白，不是亮面
_SKIN = re.compile(r"皮肤|肤色|手臂|胳膊|脖子|耳朵|(?<!鬼)脸$|(?<![扶把水选歌拉助推舵])手$|(?<![桌椅裤火子])腿$|(?<![桌椅裤床])脚$"
                   r"|\b(?:skin|faces?|arms?|forearms?|hands?|legs?|thighs?|necks?|ears?|limbs?|foot|feet)$", re.I)
_HAIR = re.compile(r"头发|发型|辫子|刘海|胡子|胡须|眉毛|\b(?:hair|hairstyle|haircut|afro|wig|beard|mustache|moustache|eyebrows?)\b", re.I)
_SAME_TINT, _SAME_LIGHT = 0.08, 0.15  # 两处皮肤（两处头发）算同一种料：色味、受光面的明度差不到这么多
_NECK = (0.028, 0.25, 0.15)  # 没认出来的皮肤（脖子、耳朵）：色味和皮肤差不到这么多、不到皮肤的这么多倍大、又有这么多的边挨着皮肤
_SEAM = 0.08  # 和皮肤之间有一段没有真边界（量过才知道）：这一段占到自己周长的这么多就算，不论大小
_BODY = re.compile(r"\b(?:necklines?|shoulders?|chests?|collarbones?|elbows?|knees?|wrists?|fingers?|thumbs?|cheeks?|chins?|foreheads?|bell(?:y|ies))$", re.I)  # 说的是身上的部位，可能露着也可能穿着：颜色像皮肤的才是
_CLOTH = re.compile(r"衣|裤|裙|帽|鞋|袜|配饰|领|\b(?:shirt|jacket|coat|dress|sweater|cardigan|suit|robe|scarf|hat|cap|glove|sock|stocking|tights)s?\b", re.I)
_MAIN, _WARM = 0.15, 0.03  # 一样叫皮肤的东西里，占到前者的料才可能是皮肤；a、b 都是正的、色味到后者算暖色
_LIT = 0.7  # 受光面的明度：按面积排，这个位置上的
# ---- 抹平柔光 ----
_HARD, _JUMP = 0.30, 0.04  # 真边界：紧挨着分界跳的，占两片整体差的前者以上，又至少有后者这么多明度。样张里柔和的渐变在 0.2 以下，真边界在 0.4 以上
_PLAINLY = 0.06  # 紧挨着就跳了这么多的，一眼看得见，不论两边整体差多少（狼的眼白和深色的毛，毛茸茸的边）
_MORE = 0.6  # 力度的这个次方乘在上面几个门槛上
_SURELY = 3.0  # 真边界最多按门槛的这么多倍算；不是同一种料的，也算这么多
_ACROSS = (0.12, 0.02)  # 被别的东西整个隔断的两片，明度、色味差不到这么多就是一片
_FACING = (0.85, 0.30)  # 皮肤：面积数到前者的那里，又比照常挑的亮出后者，是脸有大半在暗处，用亮的；差得少的是深色皮肤上的反光，不用
_SIDE = 0.7  # 并起来的一片用哪里的颜色：按明度从暗到亮、面积数到这里的（受光的那一面，不取平均，平均了发灰）
# ---- 分档 ----
_FLAT, _LOUD = 0.045, 0.12  # 一种料里明度的散布不到前者，也没有哪一片离底色到后者这么远（脚下、车底的影子）：一个底色就够
_ROUGH, _STARK, _EXTRA = 0.055, 0.14, 1  # 分到最多的档数，明度的散布还有前者这么多，或者有一片离得太远：多给 _EXTRA 档。只许一档时看后者：黑白相间的鞋不能平均成灰
_PART = 0.11  # 挨着、照片上分得清的两片归进同一档，等于把小的那片画偏这么多明度
_SEEN, _SURE = 0.03, 0.10  # 明度差不到前者的本来就看不出是两片；差到后者就是十分清楚
_UNSEEN, _HELD, _SCATTERED = 0.05, 0.4, 0.6  # 小片和旁边差不到第一个，又有第二个这么多的边挨着它，就是看不出边；一样东西最大的一片不到整样的第三个，就是只剩零碎
_TOUCH = 0.35  # 挨着的是两样东西（手搭在脸上）：明度一样也要分开，分量按这么清楚算
_TURNED = 4.0  # 明暗颠倒，代价是归进同一档的这么多倍
_MELT = 1.5  # 软的分界归进了两档，代价是归进同一档的这么多倍
_CUTS = 20  # 从哪里切：最多试这么多个位置
# ---- 并色 ----
SPARE = 1  # 先并到比上限少这么多种，留给分色
_BRIGHT, _DIM = 0.6, 0.35  # 明度不到前者的，色味的差按比例放大，最多除以后者
_TINTED = 3.0  # 色味差一份，顶明度差这么多份：深浅差一点看不出来，色味差一点就不是那种料了
_AGAINST, _GREY = 2.0, 0.012  # 一暖一冷的两种颜色，色味的差再多算这么多倍：奶油的暖白并进镜框的冷白，数值差得不多，看着却换了颜色；色度不到后者的差不多是灰，不算
_FEATURE = 3.0  # 五官的分量加到这么多倍
FRESH = 9  # 放大的窗口里，全图没有的颜色最多另开这么多种（之后整幅画的总数还要再收一次）
_NEAR = 0.03  # 离定死的颜色（皮肤）不到这么远的才并给它
_FAMED = 4  # 皮肤的色样最多几个不许变（面积大的先占）：一群人各有各的肤色时，剩下的照常并
_CRUMB = 0.006  # 占画面不到这么多的小片，和旁边分不分得开没那么要紧，按大小折算：照片上本来就看不见的，不硬调出来
_SAME = 0.02  # 差不到这么多的两种颜色看不出是两种：有没有超过上限都并
_TELL, _TELL_KIN = 0.25, 0.12  # 挨着的两种并了就少一条轮廓：等于把小的那种画偏这么多（两样东西；一样东西里面）
_TOLD = (0.02, 0.07)  # 原来差不到前者的看不出是两种，不算；差到后者的算足，中间按比例：两件薄荷绿的衣服宁可并在一起，也别各自并成米白
# ---- 色样本 ----
_REACH = 0.14  # 窗口里的一片离全图那一档的明度不到这么多，才用全图的色样


def tint(color: np.ndarray) -> np.ndarray:
    """色味除以明度：同一种料在亮处、暗处差不多。"""
    color = np.asarray(color, np.float64)
    return color[..., 1:] / np.maximum(color[..., :1], 0.12)


def dim(light) -> np.ndarray:
    """暗的颜色，色味差一点就换了颜色（暗棕和暗红，提纯之后更明显）：比色味时除以它。"""
    return np.clip(np.asarray(light, np.float64) / _BRIGHT, _DIM, 1.0)


def alike(one: np.ndarray, two: np.ndarray, pure: bool = False) -> bool:
    """像不像同一种料，只差受光：明暗差得多，色味才许差一点；一样亮的两片，色味不同就是两种料。pure：知道这样东西只有一种料。"""
    p, q = tint(one), tint(two)
    big, small = max(np.hypot(*p), np.hypot(*q)), min(np.hypot(*p), np.hypot(*q))
    if small > _PLAIN and abs(math.degrees(math.atan2(p[0] * q[1] - p[1] * q[0], float(p @ q)))) > _HUE:
        return False
    lit = _EVEN + (1.0 - _EVEN) * min(1.0, abs(float(one[0] - two[0])) / _LIGHTER)
    return float(np.hypot(*(p - q))) <= lit * max(_PURE if pure else _TINT, _TINT_SHARE * big)


def skinny(name: str) -> bool:
    """名字说的是不是皮肤（local_sketch 写的「人-皮肤」，或者别人写的「左手」「face」）。"""
    return bool(_SKIN.search(name.split("-")[-1]))


def hairy(name: str) -> bool:
    return bool(_HAIR.search(name.split("-")[-1]))


def _other(lead: np.ndarray, color: np.ndarray, size: float) -> bool:
    """皮肤上的一片其实是别的：嘴里、眼睛（暗得多），牙、眼白（小、亮、淡），嘴唇、舌头（比同样明暗的皮肤红）。"""
    small, bright, pale = _TOOTH
    drop = lead[0] - color[0]
    red = tint(color)[0] - tint(lead)[0] > (_RED if drop > 0 else _RED_LIT) * drop + _REDDER
    return bool(red or color[0] < _DEEP * lead[0] or size < small and -drop > bright and np.hypot(*tint(color)) < pale * np.hypot(*tint(lead)))


def _warm(color: np.ndarray) -> bool:
    return bool(color[1] > 0 and color[2] > 0 and np.hypot(*tint(color)) >= _WARM)


def _lit(light: np.ndarray, area: np.ndarray) -> float:
    order = np.argsort(light, kind="stable")
    return float(light[order][np.searchsorted(np.cumsum(area[order]), _LIT * area.sum())])


def stuffs(color: np.ndarray, area: np.ndarray, thing: np.ndarray, names: list[str]) -> tuple[np.ndarray, set[int]]:
    """（每一片是第几种料，哪几种料是皮肤）。同一样东西里色味相近的是一种，从大到小归；各处的皮肤、各处的头发，差不多的合成一种。"""
    stuff = np.full(len(area), -1, np.int64)
    leads: list[int] = []
    known: dict[str, list[int]] = {"皮肤": [], "头发": []}
    for k in np.unique(thing).tolist():
        mine: list[int] = []
        skin = skinny(names[k])
        pure = skin or hairy(names[k])
        for i in sorted(np.flatnonzero(thing == k).tolist(), key=lambda i: (-area[i], i)):
            near = [s for s in mine if alike(color[leads[s]], color[i], pure) and not (skin and _other(color[leads[s]], color[i], area[i] / area[leads[s]]))]
            if skin and mine and mine[0] in near:  # 是皮肤的先归皮肤：下巴的影子和嘴唇的颜色也很近
                stuff[i] = mine[0]
            elif near:
                stuff[i] = min(near, key=lambda s: float(np.hypot(*(tint(color[leads[s]]) - tint(color[i])))))
            else:
                stuff[i] = len(leads)
                mine.append(len(leads))
                leads.append(i)
        if pure:  # 脸上墨镜、头发可能占得更多：够大的几种料里先挑暖色的
            held = {s: float(area[stuff == s].sum()) for s in mine}
            known["皮肤" if skin else "头发"].append(max((s for s in mine if held[s] >= _MAIN * sum(held.values())), key=lambda s: (skin and _warm(color[leads[s]]), held[s])))
    size = np.bincount(stuff, area)
    if any(_warm(color[leads[s]]) for s in known["皮肤"]):  # 画面里有暖色的皮肤，灰白的（脸上那副白眼镜）就不是；黑白照片都是灰的，照算
        known["皮肤"] = [s for s in known["皮肤"] if _warm(color[leads[s]])]
    skins: set[int] = set()
    for name, group in known.items():
        group.sort(key=lambda s: (-size[s], s))
        middle = {s: np.average(color[stuff == s], axis=0, weights=area[stuff == s]) for s in group}
        lit = {s: _lit(color[stuff == s, 0], area[stuff == s]) for s in group}
        kept: list[int] = []
        for s in group:
            same = next((t for t in kept if np.hypot(*(tint(middle[s]) - tint(middle[t]))) <= _SAME_TINT and abs(lit[s] - lit[t]) <= _SAME_LIGHT), None)
            if same is None:
                kept.append(s)
            else:
                stuff[stuff == s] = same
        skins |= set(kept) if name == "皮肤" else set()
    return stuff, skins


def real(side: dict, color: np.ndarray, amount: float) -> float:
    """这条分界是不是真边界，到 1 算是：紧挨着分界跳的，占两片整体差的多少，又跳了多少；跳得一眼就看得见的，不论占多少。"""
    return float(_firm(np.array([side["jump"]]), side, color, amount)[0])


def loose(side: dict, color: np.ndarray, amount: float) -> float:
    """这条分界有多长一段不是真边界（0 到 1）。"""
    return float((_firm(side["jumps"], side, color, amount) < 1.0).mean())


def _firm(jump: np.ndarray, side: dict, color: np.ndarray, amount: float) -> np.ndarray:
    step = np.asarray(color[side["a"]], np.float64) - np.asarray(color[side["b"]], np.float64)
    whole = max(math.hypot(step[0], 2.0 * math.hypot(step[1], step[2])), 0.03)
    return np.maximum(np.minimum(jump / whole / _HARD, jump / _JUMP), jump / _PLAINLY) / max(amount, 1e-6) ** _MORE


def _side(color: np.ndarray, area: np.ndarray, share: float = _SIDE) -> np.ndarray:
    """几片并起来用什么颜色：受光那一面的。"""
    order = np.argsort(color[:, 0], kind="stable")
    return color[order[min(np.searchsorted(np.cumsum(area[order]), share * area.sum()), len(order) - 1)]]


def calmed(color: np.ndarray, area: np.ndarray, thing: np.ndarray, sides: list[dict], amount: float, exact: list[bool], bare: list[bool] | None = None) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """抹平柔光：扁平插画只画真有边界的明暗。一样东西里同一种料的两片，中间没有真边界的并成一片，从最软的并起；
    并起来的两组之间主要是真边界的不许并，哪怕都和第三片是软的（两条腿都和胳膊是软的，腿和腿之间却有清楚的边）。
    sides 里要有 "jump"（sketch._pried）；exact：哪几样是量准的五官，不动；
    bare：哪几样是皮肤，大半张脸在暗处的也用受光那边的颜色。返回 (每一片的新编号, 新的每一片的颜色, 各由哪一片领头)。"""
    link: dict[tuple[int, int], list[float]] = {}
    for item in sides:
        a, b = item["a"], item["b"]
        if thing[a] != thing[b]:
            continue
        big, small = (a, b) if area[a] >= area[b] else (b, a)
        same = not exact[thing[a]] and alike(color[big], color[small], True)
        link[min(a, b), max(a, b)] = [item["length"], min(real(item, color, amount), _SURELY) if same else _SURELY]
    root = np.arange(len(area))
    while link:
        (a, b), (_length, firm) = min(link.items(), key=lambda item: (item[1][1], -item[1][0], item[0]))
        if firm >= 1.0:
            break
        root[root == b] = a
        del link[a, b]
        for pair in [pair for pair in link if b in pair]:
            length, firm = link.pop(pair)
            other = pair[0] if pair[1] == b else pair[1]
            key = (min(a, other), max(a, other))
            had = link.get(key, [0.0, 0.0])
            link[key] = [had[0] + length, (had[0] * had[1] + length * firm) / (had[0] + length)]
    # 被别的东西整个隔断的（杯子两边的桌面、椅背和椅座之间的墙）看不到分界，差得不多就也是一片
    met = {tuple(sorted((int(root[item["a"]]), int(root[item["b"]])))) for item in sides}
    isle = np.arange(len(area))
    for item in sides:
        if thing[item["a"]] == thing[item["b"]]:
            isle[isle == isle[item["b"]]] = isle[item["a"]]
    size = np.bincount(root, area, len(root))
    tops = sorted(np.unique(root).tolist(), key=lambda r: (-size[r], r))
    tone = {r: _side(color[root == r], area[root == r]) for r in tops}
    for j, r in enumerate(tops):
        for s in tops[:j]:
            if root[s] == s and thing[r] == thing[s] and not exact[thing[r]] and isle[r] != isle[s] and (min(r, s), max(r, s)) not in met \
                    and abs(tone[r][0] - tone[s][0]) < _ACROSS[0] * min(amount, 1.0) and np.hypot(*(tint(tone[r]) - tint(tone[s]))) < _ACROSS[1]:
                root[root == r] = s
                met |= {tuple(sorted((s, y if x == r else x))) for x, y in met if r in (x, y)}  # 和它有清楚的边的，也不许再并进来
                break
    into = np.unique(root, return_inverse=True)[1]
    out, lead = [], []
    for k in range(int(into.max()) + 1):
        own = np.flatnonzero(into == k)
        out.append(_side(color[own], area[own]))
        if bare is not None and bare[thing[own[0]]]:
            lit = _side(color[own], area[own], _FACING[0])
            out[-1] = lit if lit[0] - out[-1][0] > _FACING[1] else out[-1]
        lead.append(int(own[area[own].argmax()]))
    return into, np.array(out), lead


def _necks(stuff, skins, color, area, thing, sides, around, names) -> None:
    """没认出来的皮肤：一小块（脖子）挨着皮肤、颜色又几乎一样的；或者和皮肤之间有一段没有真边界、颜色也像皮肤的（草稿把一张脸拆给了
    脸、整个人和背景），不论大小；或者名字说的是身上的部位（领口、肩膀）、颜色也像皮肤的（也要量过分界，即扁平打开时）。改 stuff。"""
    tinge, share, held = _NECK
    if skins and any("real" in item for item in sides):
        known = {skin: tint(np.average(color[stuff == skin], axis=0, weights=area[stuff == skin])) for skin in sorted(skins)}
        for s in np.unique(stuff).tolist():
            own = stuff == s
            if s not in skins and all(_BODY.search(names[k]) for k in np.unique(thing[own]).tolist()):
                gap = {skin: float(np.hypot(*(tint(np.average(color[own], axis=0, weights=area[own])) - tinted))) for skin, tinted in known.items()}
                skin = min(gap, key=gap.get)
                if gap[skin] <= tinge:
                    stuff[own] = skin
    size, touch = np.bincount(stuff, area), {}
    for item in sides:
        for i, j in ((item["a"], item["b"]), (item["b"], item["a"])):
            if stuff[j] in skins and stuff[i] not in skins:
                length, soft = touch.get((int(stuff[i]), int(stuff[j])), (0.0, 0.0))
                touch[int(stuff[i]), int(stuff[j])] = length + item["length"], soft + item["length"] * item.get("loose", 0.0)
    for (s, skin), (length, soft) in sorted(touch.items(), key=lambda item: (-item[1][0], item[0])):
        own, there = stuff == s, stuff == skin
        if not own.any() or any(hairy(names[k]) or _CLOTH.search(names[k]) for k in np.unique(thing[own]).tolist()):
            continue
        edge = max(around[own].sum(), 1.0)
        if soft < _SEAM * edge and (size[s] > share * size[skin] or length < held * edge):  # 有一段没有真边界的，不论大小
            continue
        mine, other = (np.average(color[here], axis=0, weights=area[here]) for here in (own, there))
        light = color[own, 0][area[own].argmax()] if soft > 0 else mine[0]  # 量过分界的看最大的那片：连着自己的影子一平均就太暗了
        if np.hypot(*(tint(mine) - tint(other))) <= tinge and color[there, 0].min() - _SURE < light < color[there, 0].max() + _SURE:
            stuff[own] = skin


def tones(light: np.ndarray, area: np.ndarray, pairs: list[tuple], most: int, fixed: np.ndarray | None = None, extra: int = _EXTRA) -> np.ndarray:
    """一种料的各片各是第几档（0 最暗）。pairs：挨着的两片（甲, 乙, 分界占小的那片周长的多少, 是不是两样东西[, 分界有多软，0 到 1]）。
    软的分界（照片里没有真边界）尽量归进同一档：扁平画不出渐变，归进两档就凭空多一条边。
    fixed：每一档的明度已经定好（窗口用全图的色样），只管归进哪一档。"""
    count = len(light)
    share = area / area.sum()
    a, b = (np.array([pair[k] for pair in pairs], np.int64) for k in (0, 1))
    gap = light[a] - light[b] if len(pairs) else np.zeros(0)
    seen = np.abs(gap) >= _SEEN
    sure = np.array([pair[2] for pair in pairs]) * np.maximum(np.where(seen, np.minimum(np.abs(gap) / _SURE, 1.0), 0.0), [_TOUCH * pair[3] for pair in pairs])
    small = np.minimum(share[a], share[b]) * _PART**2 if len(pairs) else np.zeros(0)
    soft = np.array([pair[4] if len(pair) > 4 else 0.0 for pair in pairs])
    sure = sure * (1.0 - soft)

    def cost(level: np.ndarray, kinds: int) -> float:
        if fixed is None:
            held = np.maximum(np.bincount(level, share, kinds), 1e-12)
            middle = np.bincount(level, share * light, kinds) / held
        else:
            middle = fixed
        step = level[a] - level[b]
        return float((share * (light - middle[level]) ** 2).sum() + (small * sure * (step == 0)).sum() + _MELT * (small * soft * (step != 0)).sum() + _TURNED * (small * seen * (step * gap < 0)).sum())

    def rough(level: np.ndarray, limit: float, loud: bool = True) -> bool:
        """这样分还不够：明度散得开，或者（loud）有一片（车底的影子）离自己那一档太远。"""
        middle = np.bincount(level, share * light) / np.maximum(np.bincount(level, share), 1e-12)
        off = np.abs(light - middle[level])
        return math.sqrt(float((share * off**2).sum())) >= limit or loud and bool(off.max() >= _LOUD)

    def settled(level: np.ndarray, kinds: int) -> tuple[float, np.ndarray]:
        """一片一片地换档，换到不能再好。"""
        now = cost(level, kinds)
        for _ in range(8):
            before = now
            for i in np.argsort(-share, kind="stable").tolist():
                for t in range(kinds):
                    if t != level[i]:
                        trial = level.copy()
                        trial[i] = t
                        value = cost(trial, kinds)
                        if value < now - 1e-12 and (fixed is not None or len(np.unique(trial)) == kinds):
                            level, now = trial, value
            if now >= before:
                break
        return now, level

    if fixed is not None:
        return settled(np.abs(light[:, None] - fixed[None]).argmin(axis=1), len(fixed))[1]
    best = np.zeros(count, np.int64)
    if count == 1 or math.sqrt(cost(best, 1)) < _FLAT and not rough(best, _FLAT):
        return best
    # 从哪里切：明度排好，间隔大的地方先试
    order = np.sort(np.unique(light))
    middles = 0.5 * (order[1:] + order[:-1])
    middles = np.sort(middles[np.argsort(-(order[1:] - order[:-1]), kind="stable")[:_CUTS]])
    now, cuts = cost(best, 1) if soft.any() else math.inf, [(m,) for m in middles.tolist()]  # 中间没有真边界的，一档要是更省就一档
    for kinds in range(2, min(most + extra, len(order)) + 1):
        if kinds > most and not (rough(best, _ROUGH) if most > 1 else rough(best, _STARK, False)):
            break
        if kinds > 2:
            cuts = sorted({tuple(sorted((*cut, m))) for cut in cuts[: 3 * _CUTS] for m in middles.tolist() if m not in cut})
        levels = [(light[:, None] > np.array(cut)[None]).sum(axis=1) for cut in cuts]
        ranked = sorted(range(len(cuts)), key=lambda k: (cost(levels[k], kinds), k))
        cuts = [cuts[k] for k in ranked]
        for k in ranked[:5]:
            value, level = settled(levels[k], kinds)
            if value < now - 1e-12:
                now, best = value, level
    return best


def _pairs(member: np.ndarray, sides: list[dict], around: np.ndarray, thing: np.ndarray) -> list[tuple[int, int, float, bool, float]]:
    """一种料里挨着的各对（tones 要的那样）。两样东西还是一种料的只有皮肤、头发：一张脸被草稿拆成了两样，分界只有一段是软的也算软。"""
    place = {int(i): k for k, i in enumerate(member)}
    return [(place[a], place[b], min(1.0, 2.0 * item["length"] / max(min(around[a], around[b]), 1.0)), bool(thing[a] != thing[b]), max(0.0, 1.0 - item.get("real", 1.0), item.get("loose", 0.0) if thing[a] != thing[b] else 0.0))
            for item in sides if (a := item["a"]) in place and (b := item["b"]) in place]


def gather(color: np.ndarray, area: np.ndarray, thing: np.ndarray, sides: list[dict], names: list[str], most: int,
           book: dict | None = None, origin: list[int | None] | None = None, exact: list[bool] | None = None) -> tuple[np.ndarray, dict]:
    """（每一片用第几个色样，{"stuffs": 每个色样是第几种料, "skins": 哪几种料是皮肤, "lent": {用全图色样的: 全图的第几个}, "flat": 有没有抹平过柔光}）。
    sides：谁挨着谁（sketch._boundaries）。book：全图定好的色样本；origin：窗口里每样东西是全图的第几样；exact：哪几样是已经量准的五官。"""
    color, area, thing = np.asarray(color, np.float64), np.asarray(area, np.float64), np.asarray(thing)
    stuff, skins = stuffs(color, area, thing, names)
    around = np.zeros(len(area))
    for item in sides:
        around[item["a"]] += item["length"]
        around[item["b"]] += item["length"]
    _necks(stuff, skins, color, area, thing, sides, around, names)
    swatch, kinds, borrowed = np.full(len(area), -1, np.int64), [], {}
    for s in np.unique(stuff).tolist():
        member = np.flatnonzero(stuff == s)
        if book is not None:
            pure = any(skinny(names[k]) or hairy(names[k]) for k in np.unique(thing[member]).tolist())
            member = _borrow(s, member, (s in skins, pure), color, area, thing, sides, around, book, origin or [], swatch, kinds, borrowed)
            if not len(member):
                continue
        level = np.unique(tones(color[member, 0], area[member], _pairs(member, sides, around, thing), most, extra=0 if s in skins else _EXTRA), return_inverse=True)[1]
        swatch[member] = len(kinds) + level
        kinds += [s] * (int(level.max()) + 1)
    # 照片上看不出边的零碎（草稿认错的一片天空，被挤得只剩几小块，和墙一样的颜色）：跟着挨得最多的那片走，别为了它那种料的平均色冒出几个斑来
    whole, main = np.bincount(thing, area), np.zeros(int(thing.max()) + 1)
    np.maximum.at(main, thing, area)
    named = [skinny(name) or hairy(name) or bool(exact and exact[k]) for k, name in enumerate(names)]
    loose = (area < _CRUMB * area.sum()) & (main < _SCATTERED * whole)[thing] & ~np.array(named)[thing]
    reach: dict[int, tuple[float, int]] = {}
    for item in sides:
        for i, j in ((item["a"], item["b"]), (item["b"], item["a"])):
            if loose[i] and area[j] > area[i] and np.linalg.norm(color[i] - color[j]) < _UNSEEN and item["length"] > reach.get(i, (_HELD * around[i], -1))[0]:
                reach[i] = item["length"], j
    for i in sorted(reach, key=lambda i: (-area[i], i)):
        swatch[i] = swatch[reach[i][1]]
    return swatch, {"stuffs": np.array(kinds, np.int64), "skins": skins, "lent": borrowed, "flat": any("real" in item for item in sides)}


def _borrow(s, member, known_as, color, area, thing, sides, around, book, origin, swatch, kinds, borrowed) -> np.ndarray:
    """窗口里的一种料和全图里的是同一种：用全图的色样。返回剩下对不上的几片。"""
    skin, pure = known_as
    lead = int(member[area[member].argmax()])
    home = origin[thing[lead]] if thing[lead] < len(origin) else None
    able = [item for item in book["stuffs"] if (skin and item["skin"] or home is not None and home in item["things"]) and alike(item["color"], color[lead], pure)]
    if not able:
        return member
    item = min(able, key=lambda item: (home not in item["things"], float(np.linalg.norm(item["color"] - color[lead]))))
    level = tones(color[member, 0], area[member], _pairs(member, sides, around, thing), len(item["light"]), item["light"])
    near = np.abs(color[member, 0] - item["light"][level]) <= _REACH
    known = {main: own for own, main in borrowed.items()}
    for i, t in zip(member[near].tolist(), level[near].tolist()):
        main = item["swatches"][t]
        if main not in known:
            known[main] = len(kinds)
            borrowed[len(kinds)] = main
            kinds.append(s)
        swatch[i] = known[main]
    return member[~near]


def noted(source: dict, designed: dict, board: dict) -> dict:
    """全图定好的色样本，给放大的窗口用；"dear"：皮肤的颜色，最后凑总色数时也不许动。"""
    swatch, kinds, thing = np.asarray(source["swatch"]), source["book"]["stuffs"], np.asarray(source["thing"])
    color, size = np.asarray(board["fill"], np.float64), np.asarray(board["area"], np.float64)
    out = []
    for s in np.unique(kinds).tolist():
        own = np.flatnonzero(kinds == s)
        own = own[np.argsort(color[own, 0], kind="stable")]
        out.append({"skin": s in source["book"]["skins"], "things": set(thing[np.isin(swatch, own)].tolist()), "color": color[own[size[own].argmax()]],
                    "light": color[own, 0], "swatches": own.tolist()})
    return {"stuffs": out, "fill": np.asarray(designed["fill"], np.float64), "hex": list(designed["hex"]), "dear": [designed["hex"][k] for k in famed(source, board)],
            "flat": bool(source["book"].get("flat"))}


def kept(swatch, notes: dict) -> dict:
    """重画轮廓时整片没了的，色样也不留空号。返回分区里要带上的两样。"""
    left, at = np.unique(np.asarray(swatch), return_inverse=True)
    place = {int(s): i for i, s in enumerate(left)}
    return {"swatch": at.astype(np.int64), "book": {**notes, "stuffs": notes["stuffs"][left], "lent": {place[own]: main for own, main in notes["lent"].items() if own in place}}}


def joined(swatch: np.ndarray, thing: np.ndarray, sides: list[dict]) -> np.ndarray:
    """同一样东西里挨着的、同一个色样的几片并成一片：每一片的新编号，从 0 起连着编。"""
    root = np.arange(len(swatch))

    def top(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = int(root[i])
        return i

    for item in sides:
        a, b = top(item["a"]), top(item["b"])
        if a != b and swatch[a] == swatch[b] and thing[a] == thing[b]:
            root[max(a, b)] = min(a, b)
    return np.unique([top(i) for i in range(len(root))], return_inverse=True)[1]


def board(source: dict) -> dict:
    """一个色样一个区域的分区：配色、分色都对着它做。谁挨着谁按片算好再加起来：皮肤用在好几处，手和墙挨着的那一小段不会被摊薄。"""
    from stage3.edge_routing import lab_to_hex
    from stage3.focus import palette_shares

    swatch, thing = np.asarray(source["swatch"]), np.asarray(source["thing"])
    area, color = np.asarray(source["area"], np.float64), np.asarray(source["fill"], np.float64)
    count = int(swatch.max()) + 1
    size = np.bincount(swatch, area, count)
    mean = np.stack([np.bincount(swatch, area * color[:, k], count) for k in range(3)], axis=1) / size[:, None]
    saliency = np.bincount(swatch, area * np.asarray(source["saliency"], np.float64), count) / size
    hexes = [lab_to_hex(value) for value in mean]
    around = np.zeros(len(area))
    for item in source["extraction"]["boundaries"]:
        around[item["a"]] += item["length"]
        around[item["b"]] += item["length"]
    edges: dict[tuple[int, int], dict] = {}
    least = _CRUMB * area.sum()
    for item in source["extraction"]["boundaries"]:
        i, j, n = item["a"], item["b"], item["length"]
        a, b = sorted((int(swatch[i]), int(swatch[j])))
        if a == b:
            continue
        edge = edges.setdefault((a, b), {"a": a, "b": b, "length": 0.0, "apart": 0.0, "meet": 0.0, "kin": 0.0})
        edge["length"] += n
        edge["apart"] = max(edge["apart"], item["apart"])
        edge["meet" if thing[i] != thing[j] else "kin"] += math.sqrt(n / max(min(around[i], around[j]), 1.0)) * min(1.0, min(area[i], area[j]) / least)
    lead = [int(np.flatnonzero(swatch == s)[area[swatch == s].argmax()]) for s in range(count)]
    regions = [{"id": s, "kind": "material", "material": s, "shade_level": 0, "layer": "base", "parent": -1, "detail_level": 0, "area": float(size[s]),
                "lab": [round(float(v), 4) for v in mean[s]], "hex": hexes[s]} for s in range(count)]
    boundaries = [{**edge, "type": "material" if edge["apart"] > 0.3 else "shadow", "lined": False, "edge_px": edge["length"], "supported_px": edge["length"],
                   "support": 1.0, "apart_px": edge["apart"] * edge["length"]} for _key, edge in sorted(edges.items())]
    return {**source, "labels": swatch[np.asarray(source["labels"])].astype(np.int32), "fill": mean.astype(np.float32), "mean": mean.astype(np.float32), "area": size,
            "saliency": saliency.astype(np.float32), "chroma": np.hypot(mean[:, 1], mean[:, 2]).astype(np.float32), "hex": hexes, "palette": palette_shares(hexes, size),
            "region_count": count, "thing": thing[lead],
            "extraction": {**source["extraction"], "regions": regions, "boundaries": boundaries, "materials": count, "shade_parts": 0, "details": 0}}


def settle(board: dict, most: int, fixed=(), loud=()) -> dict:
    """色样多过 most 种时两种两种地并，先并最看不出来的；并后取平均（色度取色度的平均，不发灰）。返回上好色的分区。
    分量按面积的平方根算：小东西的颜色错了一样看得见，按面积算它永远第一个被并掉。fixed：不许变的（皮肤、窗口里用全图色样的），几乎一样的才并给它；
    loud：小而要紧的（五官），分量加倍。"""
    from stage3.edge_routing import lab_to_hex
    from stage3.focus import palette_shares

    area = np.asarray(board["area"], np.float64)
    count = len(area)
    lab = np.asarray(board["fill"], np.float64).copy()
    own, chroma = lab.copy(), np.hypot(lab[:, 1], lab[:, 2])
    weight = np.sqrt(area / area.sum()) * (0.5 + np.clip(np.asarray(board["saliency"], np.float64), 0.0, 1.0))
    weight[list(loud)] *= _FEATURE
    size = area.copy()  # 并后的颜色按面积取平均：大块几乎不动
    still = np.zeros(count, bool)
    still[list(fixed)] = True
    touch = np.zeros((count, count))
    for item in board["extraction"]["boundaries"]:
        a, b = item["a"], item["b"]
        told = float(np.clip((np.linalg.norm(own[a] - own[b]) - _TOLD[0]) / (_TOLD[1] - _TOLD[0]), 0.0, 1.0))
        touch[a, b] = touch[b, a] = told * max(min(item["meet"], 1.0) * _TELL**2, min(item["kin"], 1.0) * _TELL_KIN**2) * min(weight[a], weight[b])
    live, into = np.ones(count, bool), np.arange(count)
    while np.count_nonzero(live) > 1:
        gap = lab[:, None] - lab[None]
        dark = dim(0.5 * (lab[:, None, 0] + lab[None, :, 0]))
        size_of = np.hypot(lab[:, 1], lab[:, 2])
        against = np.clip(-(lab[:, None, 1:] * lab[None, :, 1:]).sum(axis=2) / np.maximum(size_of[:, None] * size_of[None], 1e-9), 0.0, 1.0) * np.clip(np.minimum(size_of[:, None], size_of[None]) / _GREY, 0.0, 1.0)
        far = gap[..., 0] ** 2 + (_TINTED / dark) ** 2 * (1.0 + _AGAINST * against) * (gap[..., 1:] ** 2).sum(axis=2)
        cost = weight[:, None] * weight[None] / (weight[:, None] + weight[None]) * far + touch
        cost[~live[:, None] | ~live[None] | still[:, None] & still[None] | (still[:, None] | still[None]) & ((far >= _NEAR**2) | (touch > 0))] = np.inf
        np.fill_diagonal(cost, np.inf)
        if np.count_nonzero(live) <= most:
            cost[(far >= _SAME**2) | (touch > 0)] = np.inf
        if not np.isfinite(cost).any():
            break
        x, y = divmod(int(cost.argmin()), count)
        x, y = (y, x) if still[x] or not still[y] and weight[x] > weight[y] else (x, y)
        share = 0.0 if still[y] else size[x] / (size[x] + size[y])
        lab[y], chroma[y] = share * lab[x] + (1.0 - share) * lab[y], share * chroma[x] + (1.0 - share) * chroma[y]
        now = math.hypot(lab[y, 1], lab[y, 2])
        if now > 1e-6 and not still[y]:
            lab[y, 1:] *= chroma[y] / now
        weight[y], size[y] = math.hypot(weight[x], weight[y]), size[x] + size[y]
        touch[y] += touch[x]
        touch[:, y] += touch[:, x]
        live[x] = False
        into[into == x] = y
    fill = lab[into].astype(np.float32)
    names = {int(k): board["hex"][k] if still[k] else lab_to_hex(lab[k]) for k in np.flatnonzero(live)}
    hexes = [names[int(k)] for k in into]
    return {**board, "fill": fill, "hex": hexes, "chroma": np.hypot(fill[:, 1], fill[:, 2]).astype(np.float32), "palette": palette_shares(hexes, area)}


def famed(source: dict, board: dict) -> list[int]:
    """皮肤的底色和影子：颜色定死，不变也不外借。"""
    size = np.asarray(board["area"])
    own = [k for k, s in enumerate(source["book"]["stuffs"].tolist()) if s in source["book"]["skins"]]
    return sorted(own, key=lambda k: (-size[k], k))[:_FAMED]


def bare(designed: dict) -> dict:
    """每一片用回自己在照片上的颜色：找窗口的接缝时用。收拢以后窗口内外的皮肤一个颜色，比成品的颜色，接缝会从鼻子、嘴中间穿过去。"""
    return {**designed, "fill": designed["own"]} if "own" in designed else designed


def allowed(most: int, borrowed: dict[int, int], book: dict | None) -> int:
    """最多几种颜色。窗口里借来的颜色不占名额：它们在全图里算过了，占了的话，五官会被迫全并成一种。"""
    return max(most, len({book["hex"][main] for main in borrowed.values()}) + FRESH) if borrowed else most


def lent(designed: dict, borrowed: dict[int, int], book: dict | None) -> dict:
    """窗口里用全图色样的，颜色照全图的。"""
    from stage3.focus import palette_shares

    if not borrowed or book is None:
        return designed
    fill, hexes = np.asarray(designed["fill"], np.float32).copy(), list(designed["hex"])
    for own, main in borrowed.items():
        fill[own], hexes[own] = book["fill"][main], book["hex"][main]
    return {**designed, "fill": fill, "hex": hexes, "chroma": np.hypot(fill[:, 1], fill[:, 2]).astype(np.float32), "palette": palette_shares(hexes, np.asarray(designed["area"]))}


def spread(source: dict, designed: dict) -> tuple[dict, dict]:
    """配好的色样摊回每一片。返回 (分区, 上好色的分区)，色样的账到此为止，不往下带；"own" 是每一片自己在照片上的颜色。"""
    from stage3.focus import palette_shares

    at = np.asarray(source["swatch"])
    fill, hexes = np.asarray(designed["fill"])[at], [designed["hex"][s] for s in at.tolist()]
    source = {key: value for key, value in source.items() if key not in ("swatch", "book")}
    return source, {**source, "own": np.asarray(source["fill"]), "fill": fill, "hex": hexes, "chroma": np.hypot(fill[:, 1], fill[:, 2]).astype(np.float32), "palette": palette_shares(hexes, np.asarray(source["area"]))}
