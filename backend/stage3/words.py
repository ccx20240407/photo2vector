"""草稿里一样东西的名字说明什么：动物、草木、眼睛、衣服。圈东西的小模型给的是英文词，人和大模型写的草稿多是中文，两种都认。
只看最后一个词：golden retriever 是狗，dog house 不是；oak tree 是树，tree house 不是。"""

from __future__ import annotations

import re

ANIMALS = frozenset((
    "animal pet mammal wildlife creature beast dog puppy hound shepherd sheepdog greyhound collie retriever labrador poodle bulldog husky chihuahua corgi "
    "dachshund beagle dalmatian doberman rottweiler pomeranian schnauzer pug cat kitten feline bear cub teddy panda lion tiger leopard cheetah jaguar bobcat "
    "catamount monkey ape gorilla chimpanzee orangutan baboon lemur horse pony donkey mule zebra cow bull calf cattle buffalo bison sheep lamb goat ram "
    "alpaca antelope camel deer reindeer moose pig rabbit bunny hamster squirrel chipmunk mouse rat ferret fox wolf coyote raccoon badger beaver otter "
    "meerkat hedgehog koala kangaroo sloth elephant rhinoceros hippo giraffe bird owl parrot penguin duck duckling goose swan chicken hen rooster turkey "
    "eagle falcon vulture pigeon crow raven sparrow robin seal walrus frog lizard snake turtle tortoise fish").split())
_ANIMAL = re.compile(r"(动物|猫|狗|犬|兔|兔子|虎|豹|豹子|狮|狮子|狼|狐狸|熊|熊猫|猴|猴子|猩猩|马|驴|牛|羊|鹿|猪|鼠|松鼠|大象|长颈鹿|鸟|鹰|猫头鹰|鸡|鸭|鹅|鱼|龟|蛇|蛙)$")

# 叶子占多数的才算：花、果、树干不算；秋天的树不算
PLANTS = frozenset((
    "tree grass leaf foliage bush shrub hedge lawn forest rainforest woodland jungle savanna pasture garden vine ivy fern moss algae seaweed bamboo pine fir "
    "spruce cedar maple oak birch willow palm cypress bonsai sapling seedling houseplant plant greenery vegetation crop herb weed reed sprout asparagus basil "
    "broccoli cabbage celery clover cucumber kale lettuce mint parsley pea spinach succulent cactus").split())
_NOT_GREEN = frozenset("autumn cat shoe beer zen christening family".split())
_PLANT = re.compile(r"(树|树丛|树林|树冠|森林|草|草地|草坪|草丛|草原|叶|叶子|树叶|灌木|植物|绿植|盆栽|竹子|竹林|藤蔓|苔藓|仙人掌|青菜)$")

CLOTHES = frozenset((
    "clothing garment costume uniform wear sportswear shirt blouse top jacket coat overcoat raincoat cardigan sweater sweatshirt hoodie vest suit tuxedo dress "
    "gown skirt miniskirt robe bathrobe kimono sari cape cloak shawl poncho apron overall jumpsuit wetsuit swimwear sleepwear bikini corset pant pants jeans "
    "shorts legging tights stocking pantyhose sleeve armor").split())
_WORN = re.compile(r"(衣服|皮肤|外套|大衣|上衣|毛衣|衬衫|裙|裙子|裤|裤子|长袍|披风|盔甲|袖子|身体)$")


_EYE = re.compile(r"(\beyes?|眼|眼睛|眼珠)$", re.I)


def _last(name: str) -> str:
    words = name.lower().replace("-", " ").split()
    return words[-1] if words else ""


def is_animal(name: str) -> bool:
    return _last(name) in ANIMALS or bool(_ANIMAL.search(name))


def is_plant(name: str) -> bool:
    return _last(name) in PLANTS and not _NOT_GREEN & set(name.lower().split()) or bool(_PLANT.search(name))


def is_eye(name: str) -> bool:
    return bool(_EYE.search(name))


def is_worn(name: str) -> bool:
    """衣服和身体：跟着人走，不会是正圆的。"""
    return _last(name) in CLOTHES and name.lower() not in ("counter top", "table top") or bool(_WORN.search(name))
