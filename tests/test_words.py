"""草稿里的名字说明什么（stage3/words.py）：英文看最后一个词，中文看结尾。"""

import pytest

from stage3 import words as W


@pytest.mark.parametrize("name, animal, plant, worn", [
    ("golden retriever", True, False, False), ("persian cat", True, False, False), ("橘猫", True, False, False), ("dog house", False, False, False),
    ("oak tree", False, True, False), ("草地", False, True, False), ("左边的树", False, True, False), ("houseplant", False, True, False),
    ("tree house", False, False, False), ("autumn tree", False, False, False), ("cat tree", False, False, False), ("flower", False, False, False),
    ("cardigan", False, False, True), ("lab coat", False, False, True), ("person-衣服", False, False, True), ("红裙子", False, False, True),
    ("table top", False, False, False), ("person-脸", False, False, False), ("person-头发", False, False, False), ("背景", False, False, False),
    ("", False, False, False)])
def test_names_say_what_a_thing_is(name, animal, plant, worn):
    assert (W.is_animal(name), W.is_plant(name), W.is_worn(name)) == (animal, plant, worn)


def test_eyes_are_told_from_look_alikes():
    assert W.is_eye("eye") and W.is_eye("cat eye") and W.is_eye("脸-眼睛") and not W.is_eye("eyeglasses") and not W.is_eye("buckeye") and not W.is_eye("")
