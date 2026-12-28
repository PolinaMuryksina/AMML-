"""Стратегия сравнивает стоимость нескольких действий для каждой из 15 бумаг.

По учебным дням видно, что перед заметным движением меняются объёмы
парных котировок. Связь между направлением сделок и будущей ценой
зависит от расстояния между этими котировками. Группирую события по
времени и бумаге, исключаю собственные сделки. Временная свёрточная
сеть (TCN) оценивает движение на горизонтах 2, 8 и 21 секунды.

На первых 36 учебных днях для десяти акций сравниваю покупку с отказом
от неё, а продажу на следующем шаге с более поздним выходом по заданному
правилу. При расчёте награды учитываю задержку, доступный объём и комиссии.
Эти разницы предсказывают GRU и две сети по окнам 2, 5, 10 и 18 секунд.
GRU дополнительно учится ранжировать бумаги, одну из оконных сетей и TCN
также проверяю при зеркальной смене сторон. Ещё одна сеть рассматривает
объём, расстояние между ценами котировок и направление заявок за 3, 7,
12, 19 и 26 секунд. Её прогнозы влияют на покупку и выход. Все веса
обучены заранее на открытых учебных днях.

Каждую секунду ранжирую заявки по ожидаемой прибыли в рублях. При
сохранении сигнала наращиваю позицию частями до 10 акций в заявке.
Чем слабее оценка выгоды, тем меньше разрешено вложить по сигналу
сетей. Если оценка невысока или сети сильно расходятся, для первой
покупки беру до пяти акций. Для продолжения нужен более сильный сигнал.
В низколиквидных бумагах держу не более 30 акций.
Учитываю новости и разрывы в стакане. При ослаблении сигнала, скачке
цены или перед закрытием распродаю остаток. Срочная продажа приоритетна.
"""

import re
import numpy as np

PLAN = re.compile(r"(?:ждали|по прогнозу\s*—|в план заложили)\s*(\d+)%")
METRIC = re.compile(
    r"доля (продлённых договоров|повторных заказов|оплат в срок|заявок без доработки|"
    r"отменённых заказов|просроченных оплат|заявок с доработкой|расторгнутых договоров)"
)
GOOD = ("продлённых договоров", "повторных заказов", "оплат в срок", "заявок без доработки")


def surprise(text):
    text = text.casefold()
    numbers = list(re.finditer(r"(\d+)%", text))
    plan = PLAN.search(text)
    metric = METRIC.search(text)
    if len(numbers) != 2 or not plan or not metric:
        return 0
    own = any(s in text for s in ("свою сеть", "своих площадок", "наших точек"))
    rival = any(s in text for s in ("конкурентов", "конкурирующую сеть", "соседней сети"))
    if own == rival:
        return 0
    change = sum(int(n[1]) for n in numbers) - 2 * int(plan[1])
    return change if own == (metric[1] in GOOD) else -change


def book_features(bids, asks, flow, previous):
    bid, bid_qty = bids[0]
    ask, ask_qty = asks[0]
    scale = 10000 / ask
    ask_total = sum(level[1] for level in asks)
    bid_total = sum(level[1] for level in bids)
    far_ask = asks[-1][0]
    near = sum(q for p, q in asks if p * 10000 <= ask * 10012)
    high = sum(q for p, q in asks if p * 10000 >= ask * 10020)
    old_bid, old_ask, old_flow = previous
    return [
        flow,
        old_flow,
        (far_ask - ask) * scale,
        (bid - bids[-1][0]) * scale,
        (ask - bid) * scale,
        (ask - old_ask) * scale if old_ask else 0,
        (bid - old_bid) * scale if old_bid else 0,
        ask_qty,
        bid_qty,
        near,
        high,
        bid_total,
        ask_total,
        len(asks),
        len(bids),
        (bid_total - ask_total) / (bid_total + ask_total),
        (asks[1][0] - ask) * scale if len(asks) > 1 else 0,
        (far_ask - old_ask) * scale if old_ask else 0,
    ]


def anomaly(bids, asks, flow, old_flow):
    return (
        asks
        and bids
        and (flow >= 25 or old_flow >= 25 or 10000 * asks[-1][0] >= 10012 * asks[0][0])
    )


# BEGIN TRAINED BOOK
BOOK_MEAN = -13.8328848
BOOK_TREES = (
    (
        (11, 41.5, 1, 8),
        (4, 20.6929045, 2, 5),
        (3, 36.5482731, 3, 4),
        -0.1151914,
        -1.3024965,
        (16, 4.2597706, 6, 7),
        -0.1324766,
        -3.3418442,
        (16, 30.9018679, 9, 12),
        (4, 6.6848962, 10, 11),
        0.2679908,
        -0.5397207,
        (15, 0.1482386, 13, 14),
        0.5838984,
        3.9380599,
    ),
    (
        (8, 15.5, 1, 8),
        (9, 7.5, 2, 5),
        (11, 38.5, 3, 4),
        0.4869428,
        2.6302413,
        (4, 69.0228882, 6, 7),
        -0.2681463,
        -4.2974124,
        (9, 15.5, 9, 12),
        (11, 45.5, 10, 11),
        0.4803909,
        2.5212561,
        (4, 6.8209953, 13, 14),
        0.290082,
        -0.6194616,
    ),
    (
        (11, 44.5, 1, 8),
        (4, 19.2972574, 2, 5),
        (3, 32.9235725, 3, 4),
        -0.0805639,
        -1.0466512,
        (12, 38.5, 6, 7),
        -1.3697138,
        -4.0339571,
        (16, 30.9018679, 9, 12),
        (8, 98.5, 10, 11),
        0.2044152,
        -2.1623095,
        (15, 0.2145503, 13, 14),
        0.6248307,
        3.7948232,
    ),
    (
        (8, 14.5, 1, 8),
        (0, -54.5, 2, 5),
        (3, 36.3140793, 3, 4),
        0.0900305,
        -6.3163354,
        (9, 7.5, 6, 7),
        0.5361686,
        -0.2364067,
        (0, 99.5, 9, 12),
        (1, 99.5, 10, 11),
        0.2097544,
        1.9387121,
        (2, 52.0337982, 13, 14),
        0.5184998,
        5.4943302,
    ),
    (
        (8, 18.5, 1, 8),
        (4, 21.6198521, 2, 5),
        (9, 5.5, 3, 4),
        0.7637164,
        -0.1666029,
        (7, 15.5, 6, 7),
        -1.4535749,
        -4.9793563,
        (9, 18.5, 9, 12),
        (4, 1.1884695, 10, 11),
        1.8055691,
        0.1126301,
        (0, 134.5, 13, 14),
        0.1766368,
        3.3252431,
    ),
    (
        (11, 40.5, 1, 8),
        (3, 36.5482731, 2, 5),
        (4, 3.9807341, 3, 4),
        0.0807287,
        -0.2396566,
        (15, -0.0963995, 6, 7),
        -5.1461557,
        0.115255,
        (16, 36.7379589, 9, 12),
        (4, 7.6531427, 10, 11),
        0.1481071,
        -0.5306678,
        (15, 0.1482386, 13, 14),
        0.3818031,
        2.8399501,
    ),
    (
        (4, 3.1296456, 1, 8),
        (8, 10.5, 2, 5),
        (3, 36.3140793, 3, 4),
        -0.1155451,
        -3.4076901,
        (9, 10.5, 6, 7),
        1.0824924,
        0.2340908,
        (4, 19.28514, 9, 12),
        (16, 12.7571363, 10, 11),
        -0.2380093,
        -0.038126,
        (16, 1.7336656, 13, 14),
        0.5854468,
        -2.0530871,
    ),
    (
        (11, 56.5, 1, 8),
        (2, 37.2264652, 2, 5),
        (0, -50.0, 3, 4),
        -4.5086584,
        -0.1880971,
        (3, 13.5628057, 6, 7),
        0.0470409,
        2.0275735,
        (16, 15.0972714, 9, 12),
        (8, 97.5, 10, 11),
        0.1442784,
        -1.9411104,
        (3, 3.3865875, 13, 14),
        0.2822525,
        2.761423,
    ),
    (
        (11, 33.5, 1, 8),
        (3, 36.5482731, 2, 5),
        (4, 69.0068474, 3, 4),
        -0.0790146,
        -3.1558224,
        (15, -0.1662338, 6, 7),
        -4.4976822,
        0.0552407,
        (16, 28.9111786, 9, 12),
        (4, 6.7973804, 10, 11),
        0.0921214,
        -0.4209569,
        (15, 0.2056809, 13, 14),
        0.3263655,
        2.4415845,
    ),
    (
        (4, 3.2689532, 1, 8),
        (16, 36.3551254, 2, 5),
        (0, -50.5, 3, 4),
        -3.4083775,
        0.0279867,
        (15, 0.1137802, 6, 7),
        0.2116962,
        1.9641433,
        (4, 16.3343906, 9, 12),
        (9, 6.5, 10, 11),
        0.3318347,
        -0.1465925,
        (16, 1.6916181, 13, 14),
        0.5418452,
        -1.3527602,
    ),
    (
        (15, 0.0509014, 1, 8),
        (3, 32.5057869, 2, 5),
        (4, 8.7029047, 3, 4),
        0.0096072,
        -0.4451919,
        (15, -0.0963995, 6, 7),
        -3.7027292,
        -0.060844,
        (10, 10.5, 9, 12),
        (9, 4.5, 10, 11),
        0.6826029,
        0.047297,
        (3, 3.3149178, 13, 14),
        0.2609098,
        1.7733045,
    ),
    (
        (8, 18.5, 1, 8),
        (9, 8.5, 2, 5),
        (4, 1.0743566, 3, 4),
        0.7505209,
        0.1511654,
        (4, 70.9294319, 6, 7),
        -0.1231841,
        -2.7005697,
        (1, 99.5, 9, 12),
        (0, 99.5, 10, 11),
        0.1217998,
        1.2299979,
        (2, 59.1558495, 13, 14),
        0.2412763,
        4.7699103,
    ),
    (
        (2, 37.2264652, 1, 8),
        (1, -50.0, 2, 5),
        (3, 80.1017609, 3, 4),
        -2.7541504,
        -6.6700789,
        (0, -50.0, 6, 7),
        -2.9662277,
        -0.097945,
        (1, 51.5, 9, 12),
        (0, 41.5, 10, 11),
        0.0666332,
        2.9296873,
        (9, 7.5, 13, 14),
        0.6690749,
        4.8353531,
    ),
    (
        (4, 3.2823206, 1, 8),
        (8, 8.5, 2, 5),
        (3, 20.6440229, 3, 4),
        -0.1365945,
        -2.2633533,
        (16, 75.6908951, 6, 7),
        0.1142652,
        0.479033,
        (4, 19.28514, 9, 12),
        (16, 12.7554417, 10, 11),
        -0.164598,
        -0.0101289,
        (12, 34.5, 13, 14),
        -0.3394008,
        -2.395049,
    ),
    (
        (15, 0.0501397, 1, 8),
        (3, 64.8698044, 2, 5),
        (4, 8.1534295, 3, 4),
        0.0109726,
        -0.3158697,
        (15, -0.1188458, 6, 7),
        -4.1319609,
        -0.1484778,
        (10, 10.5, 9, 12),
        (9, 5.5, 10, 11),
        0.5089426,
        0.0439893,
        (11, 95.5, 13, 14),
        0.7424865,
        2.6954589,
    ),
    (
        (15, 0.0507402, 1, 8),
        (3, 41.5754433, 2, 5),
        (4, 31.2517509, 3, 4),
        -0.0252002,
        -2.1327775,
        (15, -0.1067314, 6, 7),
        -2.8615285,
        -0.0414116,
        (16, 76.8036499, 9, 12),
        (10, 34.5, 10, 11),
        0.0838894,
        1.3412619,
        (4, 1.0836585, 13, 14),
        1.9565057,
        -0.0472009,
    ),
    (
        (4, 2.6629976, 1, 8),
        (8, 10.5, 2, 5),
        (3, 69.8334923, 3, 4),
        -0.0969077,
        -2.4753449,
        (9, 18.5, 6, 7),
        0.4729755,
        0.1081265,
        (11, 133.5, 9, 12),
        (4, 16.3343906, 10, 11),
        -0.0773091,
        -0.623146,
        (7, 44.5, 13, 14),
        0.6562286,
        7.524069,
    ),
    (
        (17, 36.3380947, 1, 8),
        (4, 19.2972574, 2, 5),
        (1, -50.0, 3, 4),
        -2.3467907,
        -0.0652232,
        (9, 38.5, 6, 7),
        -1.0112467,
        -5.7764699,
        (1, 42.5, 9, 12),
        (4, 1.3322231, 10, 11),
        0.2315377,
        -0.0023529,
        (9, 6.5, 13, 14),
        0.1072451,
        3.1822893,
    ),
    (
        (15, 0.2218254, 1, 8),
        (1, 99.5, 2, 5),
        (4, 69.5723076, 3, 4),
        -0.0296174,
        -2.1857531,
        (2, 52.7556725, 6, 7),
        0.3190113,
        5.3659529,
        (16, 64.8181648, 9, 12),
        (9, 73.5, 10, 11),
        0.1182275,
        -2.9855781,
        (9, 11.5, 13, 14),
        0.5091654,
        3.6339855,
    ),
    (
        (0, 2.5, 1, 8),
        (4, 8.9698167, 2, 5),
        (9, 8.5, 3, 4),
        0.3313211,
        -0.0284152,
        (9, 42.5, 6, 7),
        -0.2357639,
        -3.2290368,
        (16, 74.9611053, 9, 12),
        (8, 97.5, 10, 11),
        0.1230803,
        -1.7427676,
        (0, 41.0, 13, 14),
        0.3252471,
        3.2160918,
    ),
    (
        (2, 37.322113, 1, 8),
        (1, -50.0, 2, 5),
        (3, 80.1017609, 3, 4),
        -1.6949251,
        -4.7115767,
        (9, 6.5, 6, 7),
        0.4734497,
        -0.0916383,
        (1, 51.5, 9, 12),
        (0, 26.5, 10, 11),
        0.042489,
        2.0277954,
        (9, 11.5, 13, 14),
        0.7516409,
        3.899594,
    ),
    (
        (4, 3.8550502, 1, 8),
        (8, 8.5, 2, 5),
        (3, 20.6440229, 3, 4),
        -0.1100336,
        -1.4902573,
        (4, 3.8534161, 6, 7),
        0.1029696,
        5.9488674,
        (9, 42.5, 9, 12),
        (4, 85.9256783, 10, 11),
        -0.0703934,
        -1.3275121,
        (3, 5.2421801, 13, 14),
        -0.2335945,
        -4.8616753,
    ),
    (
        (15, 0.0269464, 1, 8),
        (3, 60.9529171, 2, 5),
        (4, 69.5723076, 3, 4),
        -0.0205418,
        -2.0762507,
        (16, 8.2797461, 6, 7),
        0.2031325,
        -2.7482724,
        (10, 36.5, 9, 12),
        (16, 62.8327961, 10, 11),
        0.0458874,
        0.4682014,
        (7, 7.5, 13, 14),
        -0.4061663,
        3.4347018,
    ),
    (
        (9, 9.5, 1, 8),
        (4, 0.8607704, 2, 5),
        (11, 65.5, 3, 4),
        0.5824699,
        -0.4505111,
        (4, 19.8409443, 6, 7),
        0.0864901,
        0.9741469,
        (7, 11.5, 9, 12),
        (4, 16.6714554, 10, 11),
        -0.111652,
        -0.8475335,
        (0, 99.5, 13, 14),
        0.0331874,
        0.8226315,
    ),
    (
        (4, 0.6674899, 1, 8),
        (8, 34.5, 2, 5),
        (0, 99.0, 3, 4),
        0.1095029,
        1.743792,
        (16, 55.5409889, 6, 7),
        0.3773034,
        3.0225963,
        (9, 9.5, 9, 12),
        (4, 0.8607704, 10, 11),
        0.4484532,
        0.090439,
        (2, 37.5875816, 13, 14),
        -0.1025427,
        0.0310845,
    ),
    (
        (1, 28.5, 1, 8),
        (4, 8.1370277, 2, 5),
        (8, 4.5, 3, 4),
        -0.2447566,
        0.0283599,
        (12, 69.5, 6, 7),
        -0.1447379,
        -3.8250468,
        (2, 64.6268005, 9, 12),
        (3, 30.3881197, 10, 11),
        0.5777323,
        0.0896903,
        (9, 7.5, 13, 14),
        0.0886595,
        3.967287,
    ),
    (
        (0, 2.5, 1, 8),
        (4, 17.3865299, 2, 5),
        (1, 4.5, 3, 4),
        -0.0383616,
        0.1487159,
        (12, 54.5, 6, 7),
        -0.4288758,
        -3.8058575,
        (16, 77.8006592, 9, 12),
        (4, 11.6205969, 10, 11),
        0.0693938,
        0.8683628,
        (0, 41.0, 13, 14),
        0.2370655,
        2.6762612,
    ),
    (
        (4, 0.6674899, 1, 8),
        (8, 34.5, 2, 5),
        (0, 99.0, 3, 4),
        0.0898823,
        1.4355086,
        (16, 87.6277084, 6, 7),
        0.5259868,
        4.0997869,
        (9, 9.5, 9, 12),
        (11, 70.5, 10, 11),
        0.1812359,
        -0.7358523,
        (7, 11.5, 13, 14),
        -0.1086623,
        0.0169701,
    ),
    (
        (1, 28.5, 1, 8),
        (4, 81.2265129, 2, 5),
        (8, 7.5, 3, 4),
        -0.1388103,
        0.0107382,
        (15, 0.1473495, 6, 7),
        -2.540405,
        1.0218366,
        (2, 64.6268005, 9, 12),
        (6, -52.4656181, 10, 11),
        2.1096625,
        0.1115602,
        (9, 7.5, 13, 14),
        0.0618379,
        3.5110992,
    ),
    (
        (4, 6.9475, 1, 8),
        (2, 18.6365881, 2, 5),
        (1, -49.0, 3, 4),
        -2.935582,
        -0.0385149,
        (0, 26.5, 6, 7),
        0.0743594,
        1.5105984,
        (12, 69.5, 9, 12),
        (14, 3.5, 10, 11),
        -0.097485,
        0.8629509,
        (2, 16.4004869, 13, 14),
        -5.796531,
        -0.5592824,
    ),
    (
        (0, 2.5, 1, 8),
        (9, 6.5, 2, 5),
        (11, 56.5, 3, 4),
        0.3387941,
        -0.8549321,
        (4, 16.3356543, 6, 7),
        -0.0245108,
        -0.5238618,
        (8, 97.5, 9, 12),
        (9, 87.5, 10, 11),
        0.1011037,
        0.7651939,
        (3, 3.4011444, 13, 14),
        -2.5808491,
        2.3840336,
    ),
    (
        (1, 24.5, 1, 8),
        (4, 81.2265129, 2, 5),
        (17, 17.7835636, 3, 4),
        -0.0627531,
        0.0311551,
        (15, 0.1473495, 6, 7),
        -2.2106393,
        0.9097184,
        (2, 72.0803719, 9, 12),
        (8, 98.5, 10, 11),
        0.1406062,
        -3.1198431,
        (9, 4.5, 13, 14),
        -0.5716742,
        2.9616231,
    ),
    (
        (8, 34.5, 1, 8),
        (15, 0.2217981, 2, 5),
        (3, 65.6766243, 3, 4),
        -0.0230806,
        -0.7177742,
        (2, 81.7627945, 6, 7),
        0.0633999,
        1.2386579,
        (3, 1.94766, 9, 12),
        (11, 149.5, 10, 11),
        0.0159601,
        -3.1737907,
        (16, 79.3370781, 13, 14),
        0.4479581,
        2.7778728,
    ),
    (
        (4, 0.6674899, 1, 8),
        (8, 34.5, 2, 5),
        (11, 99.5, 3, 4),
        0.062662,
        1.0475882,
        (16, 55.5409889, 6, 7),
        0.2459508,
        2.2705282,
        (8, 83.5, 9, 12),
        (9, 71.5, 10, 11),
        -0.0132343,
        0.6097227,
        (17, 1.3377488, 13, 14),
        2.4438603,
        -1.7693299,
    ),
    (
        (4, 6.9475, 1, 8),
        (2, 18.6365881, 2, 5),
        (1, -49.0, 3, 4),
        -2.5715131,
        -0.0312394,
        (0, 26.5, 6, 7),
        0.0608662,
        1.2818157,
        (12, 69.5, 9, 12),
        (4, 6.9521222, 10, 11),
        -1.976379,
        -0.0645738,
        (3, 2.448104, 13, 14),
        -0.7070887,
        -5.729168,
    ),
    (
        (1, 24.5, 1, 8),
        (4, 81.2265129, 2, 5),
        (9, 9.5, 3, 4),
        0.1223008,
        -0.0226772,
        (15, 0.1473495, 6, 7),
        -1.9679288,
        0.8158532,
        (2, 65.6060524, 9, 12),
        (8, 98.5, 10, 11),
        0.1181467,
        -2.5955868,
        (9, 7.5, 13, 14),
        -0.1350433,
        2.5738219,
    ),
    (
        (8, 7.5, 1, 8),
        (3, 19.7615814, 2, 5),
        (4, 11.8240943, 3, 4),
        -0.029836,
        -0.5453088,
        (15, -0.0585227, 6, 7),
        -1.8058497,
        0.2195945,
        (4, 2.6477208, 9, 12),
        (4, 2.6223776, 10, 11),
        0.0625935,
        1.2789865,
        (11, 122.5, 13, 14),
        -0.0355588,
        2.6119234,
    ),
    (
        (16, 69.0196571, 1, 8),
        (9, 6.5, 2, 5),
        (11, 58.0, 3, 4),
        0.3199877,
        -0.9123081,
        (16, 2.3245903, 6, 7),
        0.0350658,
        -0.0701712,
        (2, 69.0589409, 9, 10),
        6.8496754,
        (0, 41.0, 11, 12),
        0.054971,
        1.8226099,
    ),
    (
        (8, 34.5, 1, 8),
        (3, 0.7451842, 2, 5),
        (4, 109.3183174, 3, 4),
        0.0528171,
        -2.3067769,
        (5, -1.5814655, 6, 7),
        -0.2172624,
        -0.0144058,
        (9, 31.5, 9, 12),
        (4, 1.1005947, 10, 11),
        1.3224943,
        -0.1008205,
        (6, 3.2013277, 13, 14),
        -0.0167515,
        3.2102678,
    ),
    (
        (1, 28.5, 1, 8),
        (4, 21.6198521, 2, 5),
        (3, 77.7292252, 3, 4),
        0.0019032,
        -0.2468973,
        (9, 38.5, 6, 7),
        -0.3693247,
        -5.1975349,
        (2, 84.0309181, 9, 12),
        (3, 30.3881197, 10, 11),
        0.5274192,
        0.0288906,
        (9, 9.5, 13, 14),
        0.4106369,
        3.4059196,
    ),
    (
        (4, 8.1370277, 1, 8),
        (3, 5.3004873, 2, 5),
        (0, 28.5, 3, 4),
        0.0431406,
        0.9099638,
        (15, -0.3081671, 6, 7),
        -0.7159122,
        -0.0149698,
        (9, 34.5, 9, 12),
        (14, 3.5, 10, 11),
        -0.0684866,
        1.173507,
        (16, 7.6633785, 13, 14),
        -1.518692,
        0.9692744,
    ),
    (
        (11, 164.5, 1, 6),
        (12, 164.5, 2, 5),
        (9, 134.5, 3, 4),
        -0.0009414,
        1.4892786,
        3.9725525,
        (3, 2.7620227, 7, 10),
        (4, 0.9216844, 8, 9),
        -4.9246009,
        -1.3215746,
        2.2956389,
    ),
    (
        (0, 17.5, 1, 8),
        (14, 2.5, 2, 5),
        (11, 149.5, 3, 4),
        0.0160848,
        -3.2992936,
        (15, 0.2408083, 6, 7),
        -0.1267619,
        0.138566,
        (2, 81.7627945, 9, 12),
        (5, -1.2053002, 10, 11),
        1.9179603,
        0.0630568,
        (7, 11.5, 13, 14),
        0.0190872,
        3.6643039,
    ),
    (
        (4, 124.5922661, 1, 8),
        (9, 9.5, 2, 5),
        (11, 70.5, 3, 4),
        0.1365985,
        -0.8937492,
        (7, 11.5, 6, 7),
        -0.0636077,
        0.0226195,
        -2.971014,
    ),
    (
        (4, 6.9475, 1, 8),
        (14, 3.5, 2, 5),
        (3, 50.5987415, 3, 4),
        0.0381594,
        -0.1057184,
        (9, 24.5, 6, 7),
        -0.0959578,
        -0.6640678,
        (12, 69.5, 9, 12),
        (4, 6.9521222, 10, 11),
        -1.7684836,
        -0.0472316,
        (2, 16.4004869, 13, 14),
        -4.5527313,
        -0.3648264,
    ),
    (
        (1, 24.5, 1, 6),
        (12, 166.5, 2, 5),
        (4, 81.2265129, 3, 4),
        -0.0070008,
        -0.9897622,
        3.1318677,
        (2, 56.0122261, 7, 10),
        (8, 98.5, 8, 9),
        0.0886882,
        -2.1745232,
        (9, 6.5, 11, 12),
        -0.3689812,
        1.8772986,
    ),
    (
        (15, 0.0269464, 1, 8),
        (3, 71.6121178, 2, 5),
        (3, 8.3790379, 3, 4),
        0.0095105,
        -0.2219505,
        (16, 8.1860318, 6, 7),
        0.2145285,
        -2.4839966,
        (10, 36.5, 9, 12),
        (3, 1.8235974, 10, 11),
        -0.2207171,
        0.0676481,
        (7, 9.5, 13, 14),
        -0.2944897,
        2.6638078,
    ),
    (
        (5, -1.5334484, 1, 6),
        (9, 101.5, 2, 5),
        (3, 0.9043636, 3, 4),
        0.0368697,
        -0.2056293,
        4.2867246,
        (15, -0.9560387, 7, 8),
        -2.6090007,
        (9, 157.5, 9, 10),
        0.014192,
        -2.0181567,
    ),
)


# END TRAINED BOOK
def expected_book_return(features):
    value = BOOK_MEAN
    for tree in BOOK_TREES:
        node = tree[0]
        while isinstance(node, tuple):
            column, threshold, left, right = node
            node = tree[left if features[column] <= threshold else right]
        value += node
    return value


def place(s, side, qty, price):
    return {
        "type": "PLACE",
        "symbol": s,
        "side": side,
        "qty_lots": qty,
        "price_ticks": price,
        "tif": "IOC",
    }


START = 2.0
ADD = 3.0
MAX_DOWN = 0.5
REMAIN = 6.0
GRACE = 3
WINDOW = 15
HOLD = 24
CAP = 0.99
SLOTS = 3
MAX_H = 100
MAX_M = 100
MAX_L = 30
TAKE = 32.0
STOP = 40.0
MIX = 0.8
SWAP = 0.8
PATCH = 0.86
TWIN = 0.55
MIN_H = 3.0


# Три масштаба по типичной парной котировке, её разбросу, размеру
# обычной сделки и расстоянию между соседними ценами в тиках.
SCALES = {"H": (27, 20, 34, 10, 3, 2), "M": (20, 15, 25, 7, 6, 4), "L": (11, 8, 14, 5, 14, 10)}
DIM = 29
SIGNED = 7


def public_orders(obs, index):
    # Две встречные котировки одинакового размера с одной временной
    # отметкой образуют пару. Склеиваем части одной агрессивной заявки.
    own = {r.get("trade_id") for r in obs["reports"] if r["event_type"] == "OWN_FILL"}
    resting = {r.get("book_order_id") for r in obs["reports"] if r["event_type"] == "OWN_REST"}
    last = None
    groups = []
    for e in obs["book_events"]:
        kind = e["event_type"]
        if kind != "ADD" and kind != "TRADE":
            continue
        take = kind == "TRADE"
        if e.get("book_order_id") in resting or (take and e.get("trade_id") in own):
            continue
        i = index[e["symbol"]]
        sign = 1 if e["aggressor_side" if take else "side"] == "BUY" else -1
        n = e["qty_lots"]
        price = e["price_kopecks"]
        key = (i, e.get("sim_at", e.get("seq")), take)
        if key == last and take and groups[-1][2] == sign:
            groups[-1][3] += n
        elif (
            key == last
            and not take
            and groups[-1][1] == 0
            and groups[-1][2] == -sign
            and groups[-1][3] == n
        ):
            groups[-1][1] = 2
            groups[-1][4] = abs(price - groups[-1][4])
        else:
            groups.append([i, int(take), sign, n, price])
        last = key
    return groups


def event_row(groups, scales):
    rows = [[0.0] * DIM for _ in scales]
    for i, kind, sign, n, p in groups:
        a, low, high, clip, cut, unit, tick = scales[i]
        r = rows[i]
        if kind == 1:
            r[0] += sign
            r[1] += sign * min(n / clip, 1.3)
            r[2] += sign * min(1.0, max(0.0, (n - clip) / clip))
            r[7] += 1
            r[8] += min(n / clip, 1.3)
            r[9] += min(1.0, max(0.0, (n - clip) / clip))
            continue
        if not kind and n <= clip:
            r[3] += sign
            r[4] += sign * n / clip
            r[10] += 1
            continue
        size = n / a
        big = n > high
        small = n < low
        r[11] += big
        r[12] += small
        r[13] += 1
        r[14] = max(r[14], size)
        r[15] += size - 1
        if not kind:
            r[5] += sign
            r[6] += sign * big
            r[16] += 1
        else:
            width = p // tick
            tight = width < cut
            r[17] += tight
            r[18] += not tight
            r[19] += tight and big
            r[20] += not tight and big
            r[21] += small and not tight
            r[22] += min(2.0, (width - cut) / unit)
            r[23] += min(2.0, (width - cut) / unit) * big
            r[24] += width < unit
            r[25] += width >= 2 * unit
            r[26] += width >= 2 * unit and big
            r[27] += width == cut
    for row, sc in zip(rows, scales):
        row[28] = (sc[0] - 20) / 9
    return rows


# Веса сети по слоям и масштабы для входных данных.
DILATIONS = [1, 2, 4, 4]
NORM = np.frombuffer(
    bytes.fromhex(
        "09a8753f8360093fae47613eb52eae3eae47613e4375023fae47613efcc29d3f47ee263fae47613e7ef4b33e6b3eaa3eae47613e4c158b3f"
        "47d5563f99d09f3e985d0a3f3f99043fe4fc1a3fae47613eae47613eae47613e85e9293ff4296f3e9433683e54d1fb3eae47613eb26a853e"
        "37403b3f"
    ),
    "<f4",
).reshape((29,))
WEIGHTS = [
    np.frombuffer(
        bytes.fromhex(
            "fef2043d890efebc2d4115bbe7c4ee3c134cf2bb3afca63e263a1e3d4d5832bae0ddccbc10eda7beee5f64bdec95f7bc140d7a3d322bfd3c"
            "75f6683e5b36903c59ace7bdba7106be7e32143d86ae0cbd8cfec43de2f3d3bcaa3b18bd96453e3c1deb72bc89e69c3cbbeab7bdffbf1f3d"
            "2d5182bcbeb3903d894412bd379697b92047ec3c6499f2bdb154d03cf9ffb33b7c9eb3bd718dcabcfefb253e3f1a983ced2c5b3d35fd99bd"
            "8c9a31bcf28a8e3c421c073dc9ae163dcb1700bc4ff8f0bc1619273cc60d01becf6c09bd999816bd181c8bbd00c7043e1b7a643d82cc48be"
            "8b7e263eb63d373e1a2e57be024187bd02b5ee3db8bb67be14ac6dbe515e8e3e85f4b9be1e9cf5bdf4fdb43db1a605bd4d1f7b3e2442a23e"
            "9761bcbeb8952ebd3e0775bb5bcba3bddb7f19be6016b43c7e9138bdc9ce173e683b873dc92795bca99d4d3dfc0694be6657f7bb7737a63c"
            "3ad8573d34f7b83bd43b523efe4b1ebcb3258e3c845707be2e34033cd807bdbce66c0d3d08664ebddc380e3c723c33bd0f9a003d9d55923d"
            "c2c6693b112d433dd76a183c36ae3e3d1970c2bc3e164d3cc93354bc256e1cbdd295b9bb48fe21bd6f533dbeec0c783c7631423de56d80bc"
            "9cfc29bc7ac2ab3c4bb5f73bd5fdd23c7cecdb3c7a58943d4edeaabd170085bd46fbdd3d7ce83cb9a678103ea13a09bd4cf526bdfaa41abd"
            "846014bdc6bf493df2490f3deff9bf3d9cc0acbce0c546bd8e0edb3d98d74fbdfc133e3d926c763ddbe8903d424ed13ce578463be276b63b"
            "e62e57bdec33cc3d68c901bd59413fbd269e67bc222318bd080513be1f651e3dc04d57bc4666393e6fefbdbcf2549abcdbfabd3b76035dbd"
            "86f9adb81478363d203cd2bd74e7873d0b3ef1bc8d560cbc54432dbdf6f46fbc6701ff3b0b4581bd58e17a3dcc8689bd0cf346bdffd3993d"
            "b8223bbd09cc88bd0203f5bbeb99593cfb4b02beb26aa7bdd48d04bea9dd3abdbed8623d79595ebc76b496bd73ffb9bd01f1833d100518be"
            "ad7992bc4e4062beedc55abd9b3fa03ddbffc93ca32f223b6502ab3dc180e33b12ce2f3c1cc4fd3df50e8ebc8ab69e3cfaa3d0bd3c3ded3c"
            "fe224c3d7e4d91bdb9a6953d179ef1bc76ebc4bc34facfbd747cfdbb0cb4153bf2b962be3b35283d360d92bddb831c3b8d8d23bd07a39ebc"
            "df8a16bdf77ac53a521a7a3d7251aebc18a000bee16d653af0666d3d9a88873e21f6adbdd64d4fbd965fd13cda85e03e822e983d80c1393e"
            "7842423ebbbe873ea73d0dbeaf2f1abe5d583cbe1ab27bbd1a26b73ed72f4abda130873e1ff12bbdf5f2ffbd7b6c1e3e7977f7bc1de2813e"
            "75caf93e4eef003e9ad149bb91bc76bbcff7f9bdd3e7263b52102ebda75bd5bdeb2f28bda452a63b1938963dc17d26bdf90cfd3bf8e954bc"
            "c9d39dbd800f93bcf1aac5bd6ee04ebd4bbd2cbd74e0cd3c1263b3bc3413d23cd2e98c3df9b2b2bdf6b20fbeffdfabbd501b65be45a1a8be"
            "8b0525bee56ec0bcd1cde7be6ee5d0baffdfcdbecb4d3e3e854c9dbe78c2ff3d600d96bec9eb98be4e821cbec0bb38bdb7e101bd54e12abe"
            "2950503e74837dbe8ae93ebd235e0ebe12d8a3bebe22a8bd933e8fbd6aa58abec182a9bda480af3c838101bea3e78dbd2e2839be6f72553e"
            "9adfadbdf5197e3ed58520be1b08373e62c5a7bd787f01bdc05169bece5e39be8fc35ebe9b73dfbd6c89a0bddc14383e52ae7b3d745cdd3d"
            "e6afd93ce084a3bd9ef8c93d52a5f7bd8b57c9bd1be98d3eef938c3d66245dbe49ea2c3daeb03abede634b3dc237acbeffedb1bd1992763d"
            "f975903ecc1b22bd1d5a9cbe6ec82ebe4e93193dd6e1193e659a0abe6f3354bdddce3c3c3391b7bed54ac03d137539bd891bd0bd72868bbd"
            "3a02c03c0760aabdf1561dbcac31b2bd5933743d0fe287bdd4320a3e8ff3403e078e1fbeec59e33d7d3eba3d49b1d1bca5df1fbd0b8202be"
            "ef5ce33ceddd3abca6a312bddb5626be0c142e3d59c4d8be2693a2bd436ded3d1e27823c8f55303e92cc263d42b7febd6c2c6a3c3e8c873b"
            "0724793d7e9d01be44d0583d5a54ca3e45d89cbd1a0d5b3dc35e9cbb7eb1523d0e71d93c7eda223ee8bd063d101006be73d7bfbd00d7cebd"
            "4bb87abeeae600bf77c844bc259a48bcf2c50abe4fd78a3d91f606bd6761c8bbf5aea7bd5ab995bd3b75863dee5c5bbd9e17d93d20b989bd"
            "eb8b183d185fedbd263422be5c073bbd40d516bc1f5d07be7e3b6f3dddffeebcf9a2a03c3271a43dafa7d5bc80d358be9419d13dd321b5bc"
            "f3520cbec55594bd2083563ee1118f3ef513083d45b6ed3d6fa38ebb740c2c3cd6fa753e7aa5ae3d5c6aedbdacef4cbfc58e753ede1efebc"
            "118742bed9da823ca4c0543ddbe8bb3eb1206e3dba1201bfabd732beadd73d3ec6b334bfeab1873ee85ceebc5d0f143b7123093ece0a82bd"
            "cc943b3b5f1461bd150e9cbde832313de8bc4dbc9bf533be023828befa0807beba9e8ebd672a66be58060c3cc4d67d3c677cf83dfccf59bc"
            "fbf724be1bbf243e1741d83d4f1778be21ff073e8cfac43c784ecabb2fdd80bd8f6c42be109912be7846c8bd71f315bdfead19befa8b25be"
            "a0e736bef7b5ac3e093a17be67fa1fbfd6c15ebe18bff4bdd7ffbfbbeae1683e8c0a1b3efbc480beb6fba4be048eacbdb0a9ccbdbbd70f3c"
            "968f01bd9dfe86bedce1d3bdd9fd4dbef5f0f7bd9c4af2bd6ab4d2bd994a0dbc85e500beaabdf9bd7e68b2bd23ef0c3ec71b42bd75bd5c3e"
            "3bb83dbe4df706bd9eca90bd6a30973d511b6ebd0b071fbec591893e243c3cbed75886bda8fd7f3db5aa16bedd6690bdc300473c37cf47be"
            "7e452ebe6cb193bd869585bdc1b055bebf82e1bd667f09bd884b00bed74fc2bd0e8ad33c4936003ec071edb92a8a0abe688f2dbe947d653d"
            "74d2b83d6d9d643cdbcdbb3dc5260fbf155791be4daf023c846e543e009aa4bd35a9173de0bad6bdfce352beaefe88bdfedd71bd04020bbd"
            "1b70543d92f507beb6d5043de43049bd61db94be9dad5bbd4e9678be0d027a3edbaa71be348d80bddbd7c2bd871d31bd211a12bff415123e"
            "32e5a7bd9776ea3d94c19bbcbbeea23d75eda3bca7450dbd2b53b0bdf107de3d054d21bdf40c793d2337d9bda14d20bd006c07be8bfcd8bd"
            "54c758bd7769b1bcb65f4e3d880888bdd39526be4579f33ca18d303dedeeacbb171f923c04090a3d73e7adbd7716d83a9bee85bdeee1a9bd"
            "556c93b91706543d2bb366bded53183dac91b5bdf8a781be8a29be3cc822d5bd41791cbe34aa433dec1b12be504ad5be4dc498bdaff20dbe"
            "635f60be13bec3be6849f1bce70c843c9aa2eabdc3faeabd5c2e36beae3458bd8ad576bea0afa33dd80d54beb435aa3dbf6a353c0b7c41bd"
            "e829883b85f5cabd87e4c23d4e8f5abbec7086bdb54bc2b9cbe282bec8cc473d1cff803dd15c883d5e85e3bb42dec4bcff98a13c53736fbc"
            "512c38be6d8dbabc95782ebcfbaf65bd5e9d0c3ec73807bd9e490ebe1e84e3bec03d923d0bd2c0bd7751c13df62663be1aa91dbd59d4bb3c"
            "cf6d1d3d9990553ddaad1a3d00d66dbc817803bebb1912be7810c03da0a63fbd30b373bec6151abe5665313c7fa49abdffd2f0baa77e3cbe"
            "c0e3bbbd91aad63ce5317ebe2f36823d837ec8bdca6022bd36f1173e582aabbd2a6be53d2c71233d16d6263ee5ba3abefd6ea83dd81448be"
            "fc638e3937c46e3d1711043e908dc83d0fb4083d7638093d4598d13dc73247bd99239dbd71b4a7bcdd6fe1bd813d33bde129383d041182bd"
            "91d68bbc0aba1dbb76b223be06b9c6bdc419383e6453b83cd189953dd66b4abddc26823ca9e415be7403d8bd97f29c3e474bbebd228bc0bc"
            "2bdadcbc78636f3e6cc300be46bf3ebef49e89bca8c1b13b5c8827be64b9333e3727423eea5127be"
        ),
        "<f4",
    ).reshape((29, 24)),
    np.frombuffer(
        bytes.fromhex(
            "b3618d3e49ae36be7bc462beccf0e03d5731ce3ea3da0cbd72a836be4d6673be1fda923eb167ec3d42dbbd3dd7339b3c246613bec337473e"
            "da07093ed0ae8abd8b74b5be9bef1fbe5215523e8585ce3d08956bbe20df26bdc837313ef845f93d"
        ),
        "<f4",
    ).reshape((24,)),
    np.frombuffer(
        bytes.fromhex(
            "3d4a04be05cd413e411c34bed8fe7fbded85093e200e7abd454d2f3e044966be6b9df7bd1aade5bd13367c3c51688d3daac301bec3f4333d"
            "cb5fa53dd5032dbe904e4d3c7c09923d889231bbc95ed1bd919030be61c7793a6c870c3ea821d83df63a463e7a533ebe2ce25ebdb31a83bd"
            "b29924bd8500efbd57fc1cbe2cb28fbe5f31c8bda1743cbd55b41dbe965e15bd7c55783e28b7853ee2d884bd5651763ef235983e8fe31f3d"
            "b1498bbd7de388be5d52ad3d604168be16a9343d3aa5febd1b2219bcf379a3bc31bfacbdbb7658bd2361ecbdd67eb2bd3ef5a1bd34542e3e"
            "001d733deed17d3db2a53b3d40e7683d5eeb80bda440a93c6422cdbc286b3abe46180dbe8c1fae3e6ea3a13c274f51bef80c1e3d6150a5bd"
            "1b92cf3b8b0a4e3d9df491bd3dec7c3db461c1bda947c9bd224e6c3df372cdbd32e76ebd4277c03b012917bd3d9804be5f803e3d4a68843d"
            "42081c3d31a41fbc21480abe25fedebb6a4e6cbdf5b4a63c704215be41df003de01dd6bd4a5baebd3561b23ba0c6bf3d809cd63df8db423e"
            "c8a0f1be73e7c53c4bb55d3e12e65bbefbf54e3e723adabd60e0f5bd926fde3cbed5513dea7ebb3def68c73dda8f833d874dac3dd91a5a3e"
            "9a48233e9905a2bcf5bc023e6851b73c0027e13c2d33d63de2bde33d6b1e313e267befbce756d0bca4e6d93d92ff6fbd81208abd1536a9be"
            "d1ad81bdce9e1cbeb171f9bdd8b190bdd98abfbdfb4727bd91402bbed3c700bef253ce3d605c20be5f4a08be9635be3d87562cbe848feabd"
            "3ae749be3273e83d637b873dd01420bef9f548bdefa417be78011ebe3561c7bceb575abee103a9bd6d1f62beb7f51bbe08d4363dc7990f3b"
            "6878d2bd707824be6f55663e19f6d5bbbeb701be42a7a43e94f3643ecceead3dd871c43d853451be3100073c4f89eabd504476bd351283bd"
            "087d6dbd9f329ebe71273abe1204cbbca86595be4da8403e077bb2be062b38bfe52931bcb2f2d8bddcb99cbd4d9fe9bd49cee0be8e1150be"
            "1d7d21be564d7b3df62880bedda640be420c14be771263beaac50f3ee321333c0dced63cbaacbdbeed74b23cd8f3f53ded09fdbad3435b3d"
            "365e0a3e34d9c9bdb2b94b3eccbc6ebc7217323d15a403bedc23393ed3db103e5979a7bd2e40773d3506a6bdf9bc333c97288abc34a793bd"
            "8c8fc93d95cd493b3a26bbbd8abd8b3dbfdf03bd228e553e318e22bd8e49e2bdd40c043efe5d73bc4469bbbc9d9b90bee69d533da8531c3e"
            "50f7c1bccf8a05be9e712b3cd574a9bd3aa87e3cd418d73d9da6d93dbdffc9bd17c248bdef7a1d3e02750e3e2f62843e45333bbeb5f5fcbc"
            "f316bbbe80f715bda20f1f3de5a46e3daeb880bd0aac3abda97a7b3e6f337abde70c9a3df372d6bda3ba703b7465e4bd6c1b2ebdeb961c3c"
            "21f8c73dc46c4d3d0a26823e96fbc0bd3fc9313ec1e0213e7cb784bc2b1e58be1a2587bb566f0b3e0ed5563d1e14523e9ea88f3d6a78cf3c"
            "2d6213be16b772bdceb6cf3d6cd498bd212f3d3e3c6e4bbea076e6bda51889bcd874dd3dae98cbbd8546eabdd3ee87bdfaa2ebbcf0536a3d"
            "9abc883c99989b3d3343cdbd3da8403dd930cb3cd7cfadbd05449f3e66ae913d80460e3df46d81bd7ccf983d314813bdb8fceb3dce90c23d"
            "8550113d3afbc6bd0e6bd53ced4396bd61a96ebcaf190b3eff7c5bbee055803bd177f1bc63d46fbd74c83a3dc158d8bc9b7c67bdf1afe93d"
            "6ea6f23de766a4bc0d7dc9bd4ea3e03cc39099bd9774893d48b383beb7b7a1bd79636e3d6383233cbcea31bd2e2702bea12335bca009fbbd"
            "20c041bb6a5420bb92148dbe9b0e38beb3b52bbeb7d96e3ef1a1c2bebf3427bd6ca3e5bd80767fbcc19e8e3d16384f3d1238a53d39f704bc"
            "d241b63db30aa2bd0a6e3ebe4246a3bc3d32b1bd959de0becdcb05be3e318f3b06c7823c04f89bbd614599bd489e25bcc4bd293e984a0ebd"
            "b5f5b3be2c6469bd05bfd4bd286b04be9d9415be97da95bd4c3cc13d69f636bda0ef703e248cf43c599f03bd148834bd50d5383b301e0ebe"
            "c658e0bdb52d01be274f82bd3c5c0ebf06094d3d6977963d56330bbe48f7a1bda0d1323e6acb263e90edd33d208e3f3e4049a4bef7b72e3e"
            "3f8200bdb6bb8fbeb0a5ad3d7e6a5ebde793493e5c1619be6dc19cbda8865bbe64407cbefb3124bc74fd94be87fcbbbe6dda13bee5f2b3be"
            "72308dbc0cb903bded5f1fbecb89d3bd37408fbef46bb9bcac9309be44ae92bc6b7c423ebc243abe02afad3d76a6bfbdf962653cef99b7bc"
            "81d3a6bc870c42bed30cbabc254a26be7784643ed4fc2abc21049a3de5e2283e902f873de2cb8d3d854d403d8485aebd68b2373d3002893d"
            "1f2a223e76ced6bd4088323dbdcb43bd1b1f0c3b5034bdbeb664f7bda93d863ee8486e3d209e783d6129b33da53f2abd846a0cbd3b860bbc"
            "023399bd597bbf3c7e315c3d35621dbed2b1c4bd86f48d3da0d6053d8288a8bdd77f203d4ddd06bdcf92393e1156d23c941d763d971bc43d"
            "ac98fcbc917aacbd7354903d662cdeba80fcedbdf408513d60a2e7bc624654bc1a8823bee0668dbd607ff73ef2032bbd104e563e629037bc"
            "3d2c53be354ab8be827e1abd5455db3c0ce306beb7b0083ddb72e0be87c2a8bd26ff663ef51653bd4ce518bef573e03def077d3e9b628dbe"
            "5af07d3d7f323c3dbc05eb3bcf92d9bb768b88be99f846be7bc55a3d97c0b5bcb66b80be708d9ebe4f3a9dbda37e993e64d8b8bd641f01be"
            "d00a74be0e5c22beacda4d3e42ccb83c813d283effaf233e53c041bda2b8b3bd6bd347bd07a614be169fe4bed2c3fcbd5ef600be7bfc3ebe"
            "10c2343ca938cb3cc8a54bbdfaae9bbd893a85bd00a612bec8eabcbd639ea4be58f1e13c49ceae3d11c9ea3cec7594bd036e05bd4efc083e"
            "8ab71bbee42b51bd4aeaf3bda336923df300473de04abcbe8900443df093a1bd6308103ecc748d3dfba4e43d1948773d7cb0afbd241a20bc"
            "2b933f3da11bdbbbcb14e83c919f7ebecaa308bc5c7b00be8ae7543de79e863d7ea348bb8abbce3d61cf293dcde2dabd1a11203e4af3ba3d"
            "ea47843c81a753bda273b83d85bf073deda0f5be6f434dbdc6bb3ebdb944c73d6491b1bd726ec6bc329a623d550ebbbdc7c1bb3d24e762bd"
            "47f139bdc0b808bdadcc8d3db4651e3cc4bd15be032c293c9145e33d01b496bd5ac3163e4758b23cfa6dd43c17e9523d1ae3d7bd84441abd"
            "66d09a3da1cbb93d43bdf63c4dde603e3f2c0cbef14d8bbd7f72af3de0a99cbce43eb13dd02178be11f3a6bd8a330cbd7165f03d75a6423d"
            "6642f53cac99b83d8aedb33cdc527cbd0357b3be30612ebd492c8d3d4a50333d735c413d38ba6d3dfc830a3ea671033e599c593d4c8a4b3e"
            "d747ff3de3eb2b3ddf1a243cdd50583df49a1cbd99653bbea27bb73c4e18ebbc5116333e68600a3cab39083f5f22dc3d11f2ef3d496c963d"
            "b7a0cabd3543f93ddec06f3d901b473e0710e13d6f75aa3c8a428d3e038cbebd16d079bd5a824d3e6188673c388c15bd7265433db602f5bc"
            "2245c23c872bb9bea1bf05be4823813d2068313db99324bd888f8bbeb1fef23ca0296fbd68787e3dd59f463de4bd07be69fb9dbdd05dfd3d"
            "96a11bbcfbf1d3bcb028163dace0893d82a8dfbdaca187bd393bebbc633398bc881ec93dad2f813c48d5553d879d44be45d54ebd1d9278bd"
            "fca37d3b6da18ebd85b110bf60ce533db9a608beec6ef5bc8c1c05bd44c690be3d2284bde584f3bdd927cb3d0016bdbd434c9d3d2bc3a13d"
            "e931ee3de3b5803e04b7c2be7b8e3d3d1484a43e3e8401bee5f92b3e579587be52b8debc3d0e13be0bea473ee998f43d6d2ba13e3bcc7f3d"
            "d042ea3dea403abe596f5ebe5a83c53d28f7003e70e0dfbc6afa8e3d6c30843dc446c23dc2228e3e153a1bbd7de1683b3a1e083e5c87d83c"
            "11992bbc785b8a3de9e4b7bd31022b3db7120ebedc86dbbcf0d389bd59c2e9bdf87db1be09af87bc0126a8bd7413b2bdc6a67dbd812f303e"
            "15bd43be754aa73e52f0623ef42f173e94cdbbbe889f33be3e4c083d68df1f3e44ab503aba0217bd25fa5fbd453a9b3db542a2bd03bd5bbe"
            "38de96bd48bd36bd14a9003e3b6534be54226c3ea60d333d29cb17bd7c8eafbd6c3d80be0b7a8e3daca73ebeeec37a3e25beb83ce0f5863c"
            "5e9ef7bd09a14b3db8a101bd6643a3be1f687ebd714e06beed73b5be0111233e94988abec354083f3904adbd7f42e9bda847a6be3a9128be"
            "85b9abbece33c7bde56803bed24dda3d9ee880bc36dab83e3655e6bd6cec163d7038d73d98a380bd0d098c3d22e5c1be7cb72fba2fce133e"
            "57b352be7034ccbd098c383e3f7c463dd262073e0e3356beeb287bbd176a7ebdc166083dddeb07bc01e8c83bfa8346ba3726583d422b34be"
            "a92663beb9e9c03c6965aa3cec42a1bec697fb3ae4f237bd791e033dbfc14a3e57f01a3b46181ebe666a4b3ec0a9b73c616c97bd4d765bbe"
            "b9a49d3d095d5e3e4261bebce2a7b13c445540be4433e3bd981c0f3e48a6b5bd07ef843e13a39dbd45188a3dcafa483da7dace3e80eefdbe"
            "802503be0688babc3248bfbef0230b3ce3fee33dad89133ebe88de3d7a6125bdee85e53d34b484bc4780f33d41d8bdbee61908bbacad20bd"
            "8afd813e1ec5923d24eb83be09baa9bcb82930bc828341bd6a0429bd35ffad3d331cd0bd2fe7743e31d4033e6af30e3e084ab03dfc65e93d"
            "a7191d3efa1e2b3eecc874be38ec90bd6066793db497bebb422d043ed9aa87bea3146fbcc13aa63ca0f9a33d34a1cb3d4c13363e7694fc3c"
            "eb521cbc5ddc8dbd8a0b963c5375e83d23d4f8bdd7ee263d2159b23d7e540b3da1e61f3e5884273e8cbcb73d9b3c333ddb73243ec03f103d"
            "051e0f3cdf39043d7cf0db3c45a3c2bed54f01be5f8139bdc200e73d376fc33d8a78973b6b7834bca7b06d3d8597bfbc27118ebd3460fdbc"
            "01c1bfbb722838bd7f446a3dfd7b363da9cf8b38c41aa43dbcbc3bbef3a162bb3696dbbe2953b73b3d87023e240fcbbdf80cc53d430aacbe"
            "6fc30dbc642cc6bd89be2fbdd3a814ba3d130ebfb90490bc393463be20bea93e00bd97be763672bd7631dabc036d583dc37ab03a70becd3d"
            "0909be3d961ed33dbf8ecd3d3ab3133dc8998dbde9c9afbcf3f3033df5eea8beb9e16ebc0885143e401117bd55fe01bdb3fdcb3da240b7bd"
            "91e0b53e87c6fdbb98e09a3d53e1a9be814adc3cba3f12bd43a61d3da34f213ef69b9bbd6fd0c13c4505073fa7d5bf3c13827d3d80a2b63d"
            "982cd33df17d103dead389bd8f6f503dce06653d3e3e92be8ff68f3c77d080bc9a883f3e979b46bbf77e203e627d1b3e0e73f7bd247005be"
            "0c78aabd1a554c3ea22e2dbe504e3e3ed0473a3d4ac9e7bc36bed83dfaaf403c406d643be78bc53b3a3d7a3d4d52393d99ba4dbeba9e6fbe"
            "72f24cbed4dbcebe4721093d4c209fbd9fe5cf3db2a7ecbd69a5283e6441b1bda39b67bcdeb6023f0bc44dbe8789963d6ccfb03ca052f13d"
            "8e1ee7bd5e0f39bdaf73693cba1c4ebebeb37fbdfc6a17be0a2aa83d295823bb632480beec010d3e877869bd2dbab33ed1d7acbda65645bd"
            "8cb44bbe6525d2bd9cc1ef3de3dc7bbe48b443bdfb9d243eedcafebba93d84bec637d7bd43911abe4b2a363e3cf6d13c4c63da3d08d0b9bd"
            "eaeee6bc7e3db2bd329cd0bd4db5eabd2161ac3d2c29d8bcfe48edbd4361e33ce72a49bda9bfddbd40d914bb00be8b3d57a0a63e3480aabc"
            "3842e83d343c39bea80b8ebe743791bd5e4dce3d3b5286bedb544cbc2fd9283d59c7673b119a203e4deddebd075fe93cda261f3f49e595bd"
            "ea017e3e8a8e0a3e4aad12beaaef37bfa66cf6bd62783ebc155670bd3ff1143e68c141bf5fe3813c740a293ddca5cbb8a4ff6ebe4d52d13d"
            "521ef13d1f5fa4beaf0e243ec5a7493ed18faebb11ae4f3dc26c3dbe8872a8be9baaf83db87f85393c6cdfbdb7acf1bdc61e1abe83fecb3e"
            "126204bec3c004bd9bae9abe859652bd1253233d1d1a4cbe246b0d3ed20c28be9385cabcc441ccbee96ec0bd858e023eeac05f3e2cf4b3bd"
            "ad04a8bd458322bec0cfc93bae31003e980b12be54b3fcbdb7286d3d4acb413cbb201e3e908b3fbe51ad99bc0b93eebdd241203e92a6013d"
            "9199a0bdd8ba973dec9e153e7ee3b6bef84238beb1a6633e21458ebd33a6ad3ee10c313ea0de00bd8797c13d5b4a44bd770c9f3c7d96893d"
            "891f743d3e9fe8bc341d823d0e18e5bdba2988bdb83c933d7591cdbd771eb83c2f977b3dc75a973d16da46be0e0e193dc7778b3dfcb68f3c"
            "a92a88bee678dc3d58204a3ed904023c9b37afbc635b85bdbbd5a33eb7e0ecbd145277bb4fcbce3dcae96bbdd043423dfa0b453e4114ea3d"
            "957ef13db66944be83f0d3bd6d73c13dd178ce3d933ca03dccfc1a3d4a6ace3c645ebe3b2992a83dd75e44be1fa058beee90853a27684ebd"
            "eb7f2f3db67ab4bc51ab8b3da772b53de1ff01bdf6af163e3d4f5cbdf1235bbdd830883d2832df3de544083d57e8a5bdea5756bc062add3c"
            "6d1b0c3eb196623dee534cbf8741ab3dc9a63dbce8605e3df3841d3d26a72a3d50f5e23c27dffabd66c6183d6dbe1d3d8e8f4ebc6231733d"
            "1cde13bdee814b3d4ce46b3dd7fd433d93a3943c80699d3d8e1be8bc52adc63c80b5aa3cc8ee1ebd0b87e13d3baf40bd6de201bfdbd52bbd"
            "2312ee3d04aaa7bd3d4f473eec48633d67f15e3d4d6e15be7564caba0952303cda001e3e63ba81bd6c263fbd3b170e3d25ea323c961b263d"
            "c98e113d35dddb3c4e8e153de87de4bd08c6bbbd8719473d1a8d3d3da60f4dbdeeaa65bc64f81fbd6811fabc7af0e13d5e3a19bdb238b93d"
            "cf80e33c7952b4bd4f3a9abdeb4da73d48d7e6bdfdbb52bd3145aebcec49003d345865bb8fcafbbd6b73043ed2c485bd6a37b53d0181d1bd"
            "fac8b7bb3c33b63c6833493c8db4093e89cfe1be352ca13d16ec22bef740993c02c5683cdef9283e7df6a1bdbada323b6354cb3c32673ebd"
            "420d7d3d65adefba923ec43d673bcb3d50f840bee930f4bd8c7e323e8f90de3d83c6843da70869bba831debd2226cbbdac6b0f3d28bfa1bc"
            "230d96bfd490c43dd926b73c64baa7bd2d0eb63df7ff423e4f2e773d5be89bbd09c6ed3dbca6483d6368653cf50d203e72c19cbcd92146bd"
            "760e8b3db0045e3d5a452dbd3d065bbe99f2ddbce54baebc71a23bbd5fbde03967fed7bd8ddfb3bd96dffebe9575c7bc06ab23bdb26c223c"
            "965e5cbd2a61a9bb6026a7bdf0c9e73c6832a23dd73bcc3d0fba52be8ed853bcae4b4a3da61d5e3d3d54283bc13a763d81abf93cd428bf3c"
            "87067c3dd847b1bd504e1ebdf08a0c3d9130593d7fa81f3d5cdec8be883f68bd5ffeccbd9a7d5dbe9a80a73dd3762f3c62bad6bd3199debc"
            "8b0e08beb20a8a3db9c6b2bd0531fdbc14d242bc644be03c6a0e7abd723aaabc79fb30bef88431bd33e85fbe042ac53edea16cbdc8ac11be"
            "a5f850bdd2cffdbdd45d54be2e746a3d68d806be990ab43dd2d43ebdb41dadbe8ae599bd10f58b3b2a97a33d68a330bdb897733d8b7c0fbe"
            "51d62c3d5e85853c0afe2abd44cf073cb86c9f3d742fcf3d73353b3e7161873b39c5a4bc756badbd9ebf0d3ed33f823dd66a4ebf7d8cac3d"
            "e95f07bdacd5513dc7a1983d6190583e1a2eeb3d3cc0f43cdba881bcb91a48bb37b7253ef7dc103e2b5dae3cbe801dbe85b7d03df2c77fbd"
            "112a2ebd4c3f853d9ad9893c64605f3e4572acbd317809bd04f6b1bdd69fcfbcea79043ebeb9d4bb275d8d3ee0762bbde062b9bc97a85c3d"
            "6ca1833e511fde3d005312bd5de4893d76f591bef2363fbd1154d83d5efbb43d57cacbbda70b08bce42ee33d6e6cdc3de3e3973d0cc960bd"
            "e43d883d2cdfe7bdad4b0a3ee3d14d3d762860bfa7fe8cbd939d443d96e5ffbcd0480dbe984ca03dc9ffbd3bc373bcbd9139943d4b93933c"
            "f06f183dcb26523dd9d678bcfb2f8c3d698c873dd7b7bcbda36a3c3df2b9d3bc9310383d454f28beaf8cefba0eab04bd7c8cc8bc7593243d"
            "d60358bfc480a43d9bfafdbda91d353df34afa3d2fd36c3e7e05b63be907793c1518a03dbdc3bd3d38383d3e4e470b3eb542babc4338c3bc"
            "ba6c6abddf06a1bcfa2bcd3d5019f7bba3a6db3d5ae387bec922993daf8500be3f93963dceb4c73a3aca123dd56e57bd994210beee1eabbc"
            "4a794fbd9161293e966cc93c4694093d7edf6fbdb708b23d1aee12be8e00863db928fcbd87c0dcbc62f47cbd2ecebd3c680b933bfbbf063d"
            "e018273c8e4b43bdc319babc20ce8cbcb85d97bdd15c52bd076d18bfc1ac3c3dff3417bd99f8843ef81908bee4f5843dca2e24bcfc7ff6bd"
            "9b9a2abde7e97fbdc4c0983ddf8fe63d1f91f13c7e328cbc53fd803d71eedebc94039b3d4fedaa3cc714f63cdd49d63d2b2302bd3e54ad3c"
            "7c068a3b68689d3d752edb3d57146f3c998fb83bad01bfbdef35203ed83b503d78dd9ebdbba58cbcadf5acbdf6cc063eebb2823e3f4f81bb"
            "9a2284bd0e963f3c535d343d17e29cbd6e1225bc33e0b8bdabe682bbabe9523df434e6bdb65e603c40ed393d3406e73c90122ebfd7c8cd3c"
            "829505bd1345babdd991f13d8658883d92ba76bcdd32b6be189a27bc06c4553d938ec4bd9d5e0d3c47f6aabde49ab93d0efd4d3ecfdfd9bc"
            "93a28abc01577b3b8b62c3bd9f09a9be6832793c2a6c00be95e4aabdfd0e033c383537be7d1c273c6ce7cfbd2c332d3ee49888bebe013dbd"
            "cd550abd910b5b3d02878f3cabf2c03c5db3b53d944d60beb4bf463de50acdbcdb70793eab29c5bdda8a8a3d5d15df3d6f24c3bd748d443e"
            "5cd7c8bd2287d1bd378985bd83bf82bd73b30ebfd398e1bddee9b63dfe44363e9d49c73df6dd76be99e6bc3be08b9f3e78d8583e9b09ec3d"
            "f5262f3e7411ef3cb4a5a73d3d7f323d5e23b93d9f5d443d49d7d0bc90f2093dd935d0bc75eb0b3e19b485bd04bc8ebd6a81c13bdd2faf3d"
            "329a1ebff9c67ebc8eead13deea98ebd9c2c0ebcb517453da4ef5ab980ab84bdb3eb563db20b70bddc114dbd54339739da26e7bda01a88bd"
            "c2c0f43e9b2203bea294283e80dbe33df7b15cbe2621c6bea8dd7fbdba8532bd1ce5b4bd7890843da21131bf23d2de3dac97aa3d5d956fbd"
            "c6b82ebec0ac59bc45913d3ef40d91be3216253e30a1293eba092d3a43f444bdfc89cbbc80c9b7bd32ca893e53b628bdbbdce7bd4ac16b3b"
            "22b276bda50b843eb16606be87d1b6bd4de0a2bd5ac9d9bbe45b51bf9bc31c3d51404a3e271b313d1183253e982dd8be2d67903df20ccebd"
            "6cfcc83d72709dbd8b2c7e3d57069abc79c747bda594c23d4756a43d5d8f1dbd95649abd7f8f383da86e7bbc12118e3dee8c1abd8cff84bd"
            "833fe23d93ed9fbcdc582abfa91ad83b93bf023d8919d1bc44c42f3e021f083efc89e6bd0e80d7bbe3dcefbcd07388bde23dd83cafb5e139"
            "58f766bddd4208bd4466ae3c0a79d9bd20c261bd2649283b9f806ebdcc59b63da023c83c64def2bd1f261fbd56ed7cbcf23b49bf366a2ebd"
            "a4b4033e17701ebba0ac9bbd70addc3dc2b32d3ec2a647bc7e63a93d247a23ba6a45f63da0621a3d77efad3d2d3b033e6428773c75a78f3b"
            "656e183eff8ae73d43ffd73d31ecfebc8c7ccfbd69daab3dea76f13ca55c123e596ed7be61738a3d9e9affbd5ad66c3dfc70adbdcf70863d"
            "e950fd3a1015c43cdde93ebdc6cb1fbc7e49dd3ddc402e3b"
        ),
        "<f4",
    ).reshape((72, 24)),
    np.frombuffer(
        bytes.fromhex(
            "18c3f93d2f2b3abc067a323e0bdd03bdc2ae8f3c51413c3e86f217bc1f761c3ed06e81bd7bedb8bde50192bcb33bd33d6cd3b93e5ba360bd"
            "3631233eade9af3cee116bbdc06814beafd0d23c3ec3bd3dd1e7c83df4e1483ece27d3bd9e009b3d"
        ),
        "<f4",
    ).reshape((24,)),
    np.frombuffer(
        bytes.fromhex(
            "473803bedef08e3c5048513d3e834dbdf94fe7bdab52133b994fe7bd1ae37b3ce2cc2f3da19f483d242b58bd505a2e3e5955bf3d50a6583d"
            "d475423d797aee3dfe6ebe3db7b2573c99c4b33d6168b93ce23c893d42978c3d62af15be09d1813d4c84233ec21d48bd2afb22bdd98406be"
            "890aa3bdacbd36bfbeed4bbefe0a6a3db5eba93d7a2100bd8eeff5bc2e1d8d3db56b173e6b0f033e6b9e413dd1cc813ecd4e6a3e06df77be"
            "4eb0d8bddb6bffbd6b9f553d7356623d009be8bd5f90bcbd80365bbe2ee09f3d836264bd0ffba8bd4a07ec3dce8e693c3edb953eafd6ad3d"
            "6d34c5bcf9e90f3efc16a93ddc09243e1155ae3ea992523d07468c3e7d8c1e3ddf3b173ed065abbe1e165e3e49d5a13d73d6ecb90595b63d"
            "a9f3b0bed27d15be9c1d863d2b9cfbbd301213bd52a7a8bd585b9a3b09d9ba3db397dbbcc9b33ebd3fdae1bcd596a33d7d0882bdb302c8bb"
            "dd4f013ee855cdbdc300a73d254aea3c7e6ca33dada0273ee96eb13d4f77ccbde2ac0ebddff5e63ce880373e4ae19b3ac4adf33d3989253e"
            "1a76843d4368943d80878e3b9dcd0e3e4783edbd7602053d92d50a3dee3bcd3d4a5bfd3d31512d3ec62a0d3ebc4a34bdee3b113e5b41143e"
            "4cdc723de73f483ee6450d3e31aee3bd2fc9803d6071e03dc53a063d0c6fb2bb3902a1be19d22ebcde8192bd349e69bdc9087f3d36c606bd"
            "32969d3ec2761a3c1e95babc4edd26bd8a4e703de1618d3dfefd213b689ed5bddeba533d3d4210be97d0b83d91ba1cbe738da3bd4eb9fdbd"
            "a71c52bdfeb1b6bc5059f53cad8bf1bda6cdc13d6a78e23c1e0ba53d190b3ebcd06300be4c4f21bc801acc3cd44c403c498f2b3d5c44e2bc"
            "e44cca3da198b6bc5829143e6c6f1f3cd8ccafbd71136f3e7436d0bbc034dcbd42e6813d609d4b3d8d208b3dde2b9dbb76aa36bd844c0cbe"
            "8c3027bf97a1e9bdef218f3c3734de3b1ff3d9bd616812bc5bbdc93dc7f8e9bd96f4bfbd7ec492befc849c3d16aafcbeb6c5ffbeb2a3693d"
            "af7130bfc1915fbef37445bed2e910bed6aed23c27d94dbd8bcd90bec7cf82bc96c05d3e00da1bbbc3a7d63c713f01bd3e8f1abd5b8a823d"
            "55d3113b0c3ea13ca87edb3ceecea03b6fff353da84b44bdea8358ba07a6083e71eb57bc9dbd553ec30f2d3e4baf093efc6a2c3dede8953e"
            "22c194bdee93863da637093a25356d3d5815d53dab196a3d6de9dabdf1a9e3bdede4803d3043ea3bb82f8f3d90db383dab82a63dfe8215be"
            "69b07ebc7868a2be0a0b03be5bbd77bd016457bdd8405f3edecfb53c669157be17c214bfec1fec3e90a8473c6ef002beb11fa2bd0c2a0cbe"
            "d914c3be5597dd3d55989bbb3e807abc1beb0abc08b72abd5f5fe5bba90a83bea7f367be3dcaf63d722bfc3b2d11a2bd1580bdbd6a75153e"
            "67c5da3d7a3e0d3c17b6f53dbd7a1abeff4be13d645b13be8f188ebd2114083dfc68d33df276913d6a2a3abe8db9dabc49568f3d0d99883d"
            "6b6709be5436213c88dbe5bc67078b3d5c2f3abe5da19ebd0c071abc28cc1e3e5ee11bbdc27e823d2cdcac3deb803abe21f0afbc7f650d3e"
            "1e1885bc4863223e61e4dabcf5dd193cb48edf3dd2891bbd52d7bf3cb0a112be4c483ebeae07b8bd03549f3d7ad6233defc510be2443dbbd"
            "cadc903e0d3d213dfcc8e8bd48861c3c3f79203cf772f1bd0f008fbe59b2013d0312e0be7db4203ef440b03e90944dbf597a423e58f583bb"
            "a4c36f3c2698b8bdb8aad6beaa6e8a3e49d4d73c2840b13d7a7cdb3c09a4c73ba9b928bddcb6c8bc44077f3da3ce1a3eaf7209bd6f00fa3d"
            "e5f69bbc4ff0d2bdbe4580bdecd117bece570e3c8ce302bd901c35be6920a7bd4e63273d18743fbd4e5ed53d82a8b53c23f0af3b27038bbd"
            "e131bd3d70bb38bde72800bd3b3a9bbda4a3af3cda2f743b9cea6cbe616e0cbe7a6b07be72acfb3cbda828bdf531b33c3ecc80ba01bfddbd"
            "48bbdebd65cb193e028e933ec3927d3e2a8c10beac1eabbd08e583bd58b8e6bd5ab01e3e67cdefbc1ca5ab3cad8a74bdc52f60bc43268c3d"
            "6a4226bd07c9adbdfe2fcb3e60ba4b3e4b6000be4d5a81bc98a822bef33d733ed15600beb6d7973dac05a5bd98e0023e15b781ba3f4972bf"
            "621ce3bd10ec9e3d029245bd76ddc73cdbb464beaee7bf3c9f0e9abe892b3bbdba5278bba151b23d0e4f96bcedbb32bea2bd66be77f5233e"
            "8cdea1bdbdcec7bdc15836be929ceabdfdb2d6bd136921bd6a3e8bbe2a01a7be7cb76abe29d971be2418283c2b53083c0f8288bd5904c63c"
            "76749ebdbada1c3d0489f4bd1672f8bd743b6abc41f5073d9799b73d0b82b43d15e86a3e8807ae3df68420bb479cd7bdd86c07be467762bd"
            "8a322ebe2bffb4bd6c839cbeafde893e4a0664bcdd59d8be2fa22bbe80d538bd8fae9abd0ea23dbdac01b53d399a90bccd29853dffece5bd"
            "8db90abd71ce0e3c359004bd2fa4173cabd597bda74babbd23d678bd81cec83d2a8c0cbd830b3a3d3e5a473cfa97dfbc76ce6f3b7cfc9c3c"
            "1a9212beca29683ee2d8713c2620e83ce419b1bc8ad971bd907bf2bdc2d8e1bd0949783d739c16bddfcedfbc32c5813df0c6b33d5cf0903e"
            "67be873e84e8f53dd3597c3d93b5163ef63f823d3cef833d24d56c3eb00e05be296514bdda8eadbdfa9efe3ec4e817bff36d473da20d97bd"
            "07f4153e37aac5bbf42a8abd1005a13e5bf676be0b5a0cbd415e02bee897ecbda4f027bca993f73d2859403e552ce73d97627ebda6140cbe"
            "09ff28bedafe923d787ea1bc1d0410bea72c6abdd8de93bd61e8263e2b91083e37d3713c06f9ec3b95828fbd9a03a53d8963a63de533753d"
            "3a37133cfcef3d3cd1ff9b3d9c01633d267cc6bd0bf82d3e53f615bdcac58e3d78eda13ccba188bd74bf9e3dd891c23deabfa03d7e311fbd"
            "8ff18fbdf91422baaf8f4f3e1988033e6513ca3db2fdd53a6b7c053d346d3b3d7323c4bd63abb43d9fbe183ee5b650bc229517bd87740fbe"
            "4687d23dfd51bebef52405bedf9cf93d22a787bd3bcff83c00bed8bdae6ecb3b9f38e4bc259f0a3c07a018bd7e2032bde0d98f3c4c585d3e"
            "78297b3d78e1ccbd8e478e3b193a0dbe2c09893e0f6dcbbd019e3f3ec3c59c3d845b8a3db10ac5bce0021ebee352ef3dc0944abd370a513d"
            "ab7af33d430d703c7bb5f13d7fc2213ce29c8b3de7db9c3c53f96c3e2c18963d397b33be5882623ed4a08f3d3f412d3b2ec02cbd08e6b43d"
            "910d5e3efb2d49be88abca3d4e97cb3dfb50efbd2ffa89bc5eafdcbc594ce53ba84f36bd6d5cc1bb1abdbfbdd14875bd4f51943d0eeaa0bd"
            "e654843dae82ad3d7d54eb3bf8649b3b5163aa3d93ec16be3a0bb23d2750afbdefb2db3d4875d03d289ceabda891063e1e54b13db935d53d"
            "ca2192bc12624b3d67f584bd246bf5beeaed35befad0fb3cdbb350bdda61913d319e8d3c26ae933d4efb323e7641ab3db33adb3c878097bd"
            "7da7323e63fdcabe9b62bdbc24e5b8bda9ac9f3dbe74573c36d02cbe72ef19be9e870e3ea995ac3dc2dad2bda9e729bd55210c3e4d0f98be"
            "5474e13a166c493c8a2a80bbf62fb53ef422043ef881203e4aaa8b3e4bc1563e708d8a3e299c813eb369143eb984bbbe8268323e2bcd633d"
            "7be64d3e96224f3eb01d59beb9eb89be9ac1ebbcd11da23d14218dbd5730833daba1ce3c2cfac4bc27823bbcc74666bce699f4bc72a016bd"
            "26837d3d4f0e02bda95335bd6e3eb9bdbc4da23da1ad20bce6ea733d42e1a33df0b7c8bdf491e93d2e7ba83c1ec7a4bdd6e6c43d8e9d093c"
            "5a63483ede62033e933fc4bcb5d9f1bc20254fbd30c41bbcd7fe56bbc153973acd21fbbd8257fcbc18c93a3e9463b83d69ff1a3dc0593f3d"
            "dd22eb3d2b38eabd9b988ebeb33c9fbecb5e5ebcc36d80bdfaafa1bce792a23dc00bc43cb4faafbdfef10ebb224144bd305975bda42b6d3d"
            "ef853dbc32d1e73e4cc0573ee1a4a03db6669d3d6a63d4bc985663bd4e45ab3ce3923d3dba47b0bd5558273ef48541be6acda53e66d2443e"
            "94111fbe042098bbe11a743d8557bd3dc9754dbe383a543e50d921bdf433d73d7287f6bd5d4481bc31613ebd5fe820bd8472e5bda759903d"
            "7ebcaebdab03bebd37811b3ec1e0e2bc2ad5e13de1dea4bc44fc3fbd3b342cbe577f0a3c9dd8c4be0714debd1c35ad3deba4853daee42cbd"
            "3e6da6bd1ce403bec05407bfaa250bbe144bf0bd4dadfdbd62a344be4066c73d8208833d90d6743ec0f5e2bd12213fbe77381dbf76d162be"
            "0f29e8bee4e332bbe9db15bfce955d3d39b65bbdec0c913ec26604be00d8123d1d5ad4be8679c9bec679bf3d9333083e30733c3c7350533d"
            "bf1429bdd877813d05722e3e5fd1b0bd1f85a33bc0ebf4bd39d0a33d6f3b113d921eb0bc39d38a3c8a80d7bd752e2e3db2dfba3df561c13c"
            "0a3e11be2042323e0f1fae3d25c80bbe565c853dd933963ca43995bd708f06bddff51dbc4ba759bc154549bd5794f5bd185e7e3bd91643be"
            "b7f130bee5be22be688c0ebb6a7eec3d82e0573df1d199bd84439d3dfe69363d3a4029bd23f9283e59ec1ebe49eb1c3e3d0fc03d3d4fdcbd"
            "b8d5bebdecbe07bd2d3076be1ea987bee6589b3ca44da2bb83bd1f3da4b3bb3b764e133d4fff74bef92f24bea8aa563df471fdbc2ef7163e"
            "c314463e47280a3e13b5903c70496b3d72a3c63dc04015be98cf67bda6adb0be74d5fabdc54db9bd29a7fa3c1144263ec8882cbe1b69a3bc"
            "f9e8863c68161fbdbcce88bd6b5e17bec7b215bd14ea7b3cbfd6293ce694c9bc449c9a3ad1ea7e3d919d23ba7684cd3c01d6663d79d03e3d"
            "edbc1e3ebbae3fbed2b61fbe2668a6be667e5ebd683e2a3d2500a43d102f90bd6ed1523d44b2b23c808df1bd6934b93e2474c7bc1c48afbc"
            "b2e6af3d44ceefbda31feb3eae05a83e097c183d91a2d33da71c023c146834becff6c13e95ff7a3e0a8924be5187d53e4b63df3e63df0bbf"
            "ce4abf3ecceb053a015d403e3c06143e15400bbf7e62ac3dd36fde3cb3dd023e9db737bdf33f8dbddf6403be6c3debbc5af2913d864b6539"
            "93ca003c9c0ab7bdf739903d50d2b8bd0959453df47af23c65d90cbeaa68e8bd70953bbdde2488be37f6873d692b513cbe085e3d3f2d803b"
            "31a9963c464396bd94e5c33cdf9299bdaf6407befa9a0bbedecacd3d1206edbdb1a574bcd20323bd8434e0bd0412003d3815e23d76ef0bbd"
            "39aa0a3d26cf2c3d36918c3c8ca834bda702e23ca4c3d8bdc4f54d3c7089d4bdd11b6d3dbe6dfebcdbf6173ee3a50b3cd5ae8eba67670c3e"
            "d5146f3dc19b593bb7e7f53cfdc3833c9a10a03eee6dd73db4fbbabc8863e8b8535d12bde3f2243dbbd4da3de3aeae3df6a638be0b17a73e"
            "513d4c3eddaa05bf207b833dc12213bde0cedd3c6d1edf3c3530f4bd6b19843d97b3743d97d2693d4d554ebd36f305bed492453ce78342be"
            "9e21a43d1a5e813c2e99b7bd4504803d1a9a18bea67f67bdb46d213e9962d03c145d5dbecdd68abe56389f3e7915fbbe9601fbbcb89ef0bc"
            "ac1cef3c272611bde08710bdf60c86bd357d22be2605c8bdbc6452bd9fe114be897602be4a6f1c3eab4c20bd8a69403e1677bb3d7242c5bd"
            "5b0f8ebea167e1bd7e542ebe1ce5413c0ebb76be7bd6263e1eff363d72e5033f186606beb5fb5cbd298232be67b14bbe4d7d633e1af9a8bd"
            "4c80543dd4d215bd2c7ed4bd717fd73c03954c3d5fa267be198362bef1f92ebea5a305be868c723ddc1e3ebd3748d5bd3d8b6ebdec03dd3d"
            "905f083ebf5cc1bc286909be1a42943c984d0e3e4ddfadbd73e0283c86d459bcc7f3d0bd314b6dbef90e253ec006353eb243c83c5789b3bc"
            "d9f8213d61ccc93e95fb6c3eec799b3e4e225fbd364f9f3c4b017a3ed1149a3c17fe1a3e6f890c3d226d943d5da047be9b21993ededf4dbe"
            "77bea0bd4ddecd3dccdaf83db4a17d3e19d3413dc286da3d0707e83df8bc3a3c5571c7bdb60cfd3cbb6808be467d933ec78b523de9ba903c"
            "dbfcbf3b8e75f73c53d4983d55e6093c05aa773d1ffc7ebd7904893d29c06ebd97fe453ecb2f91bda2e44bbd74d90e3dd863263b70f8163e"
            "087e1e3e35843ebdee8e103d3e18b93d2eab853d9ef794bd078ba5bdee4e853e10a1d13dbe69a6bde06e0f3d4c09913d68594c3d8ccae73d"
            "9d4dc9bcc9464dba38cb203e3f2d1bbed932f83daeb36cbefc6fa63d251304bc37708a3d53679dbcb13503befb8c433c495e8b3de4bc123e"
            "a29da23b74379dbc0618a3bd9f5c1bbffba4ffbd0364d63d26ddcd3c8e74f53c81d3e83d6d30773df9a5313db216173e0e084bbdf24e8c3d"
            "dfbee5bd6a64323e35f483bbcb31e1bd3db3aa3be94f2bbd9ab9c83e714a7fbe021e173ee378a9bc4ade9b3d99c817bd47a1b93d0e27cc3d"
            "277a7fbd3ff08bbd74cbbc3d791e3bbda0e72d3ea7c5ceba8a8a183cce81cfbc655d0f3e6586cfbebdab76bec1870fbe20992a3d19c4e8bc"
            "4741043de812ad3d90d1fd3c5e7768bea1f216bc52f2223dd0c6983d3ace8cbd43b88bbd7f6b5c3e7c7ecbbc2ac71c3d608608bc6b0dd8bc"
            "4600c13c51c90c3cd82b5b3d97c173bde4cb943c051703beda890fbd15b4353c12ea91bd08fdd6bdea6b37bd93cfadbd455583bd7b583b3e"
            "3dab95bc0367d8bcd1aeb7bc6520b13ce6830e3d06f9bfbda0a822be09976b3d032fbdbdd25ef8bcff37e8ba97f0b63b4514bb3d782166bd"
            "57aa8a3db0a58bbe65030cbfc30080bd203a473c9f5b62bdb88bd43d2f94c93d1ad9b3bd805d12bd11b0593d923469bd308ceb3c0397613d"
            "d66d113e8c8b91be2622963b1ddbdfbce80308bdb6dabf3d232e9dbdda3a2b3c324b473e1af44dbdd55a893e192c5c3ed468ce3da3e4aebe"
            "ddce1e3e3925febd8e1c873dad93b6bd95a1a9be4f7b4abd3d48c53deafc133d45d0bbbd8bcf723dd2eb80bd4b9775bc06d041bd6adf54bd"
            "12aedbbdf4fde83c2ec1483df58e8e3c78fab23dc31311bd301d1cbd4cb0ce3dc082713e33b68c3da353fcbc78e408bdfd3e15bcfd008abd"
            "4d2d613e6d72013ef30e523cf2082d3d0aa4b0bd4291c9bdbe46a8bdaef8933d3b40073db9812e3e45e894bd7f30033e44f0ee3d323ef73c"
            "74e414bdd8936f3d5bb2aa3d23d607bef1855ebe9b50863dcf58cf3d816172bd0889df3d5d3b743d60da4b3d0972b33d3276a7bde2c542ba"
            "c194aabd6cfc8fbd04d9ac3d9405ee3db45e053e9198a8bd5382d83cb3cec1bc9c5b7bbc22c693bd30ff04bc8833c3bc2baeaf3d4ddd0cbe"
            "9f764fbdf2b6073ee7f3463d8cd903be90fdb03b9d580dba5bf8a53cb11cc7bccd10633c1158a8bd8d92c9bb48cfedbc85a8e2bd158754bd"
            "2965d1bd524fc63d14cf373d6833b83dd6b96b3d2ed4e53d9225293dd4e3533b40fc8dbca9b918be938511be7c4a52bd0253e9bdd42ba7bd"
            "2decbc3d3e00273d259199bdfe3fa3bda37394be630f69bd8817f2bd9fbce43cb49c06be2d732b3efaaba53ce9990dbfe5f0f5bb39fc61be"
            "0ebe11bfe3a8df3c184fccbd7c66993c740309bfc3e08b3dd244b23c1213943e140e4cbe110ec4bd374d0cbe41a2d5bd86b4ac3d628d91bb"
            "ae897a3ced03b8bd66e5f4bbc2ac0cbee8d30d3e2526433be36ffc3d0b3482bbd7c5e53cf7530bbd799b99bd17ff503df1cd84bb536e763d"
            "3790c23dd1fd843de315a03e418ae13d9576113dc8d48f3ce590b23d07b0c83d33fe953de41815bc22889c3d451a083e7374e53c4e14e0bd"
            "25620b3d81fb75bd5c2220bd59f963bdc1ee0bbd15ba47bc2ff3623be3b829bd4c4504bd4e23cf3ddadf293d12d8b43ab9279e3da0ef373e"
            "37eb033d4726eb3bf966ccbc4d1bb2bd727d91befb86a73d6337f83d36389dbb35f6e5bd137d10be552efebcea58ddbdee2d47be1f94e93d"
            "1222363d329a813d8326df3d828fc43cebcb1cbcc82f14bcc4dc02bc133c38bd05f0b8be2c233ebdd45f91bcc6c7043c48bbfebc641ddc3d"
            "0ada70be531247bcdf0d8c3d88dbecbce2a404be6f4cdabdda73803d91f9f93be1bb063d302e103ee7be96bde7e6c43d0ec4b33d0beaf93b"
            "23688a3d03f7f8bc794c0d3c26264bbc7dd615beebff20bd8e52bf3c9c07c7bd356656bdfb2dbfbd543eb13d6cf0a6bccbafc0bd8299f9bc"
            "c4519d3da383903d9e6dbdbc058d28be03ce773e9b2c46bec79d9f3c550faf3d1f09a03d4883a8bd41b748bd33441e3ec5f386bd327b7f3e"
            "6515273f638cc0be4193cf3eb607ddbaff2504bed29ebdbdc44620bf7c794c3e1ae56c3a74abc83c1bd6a53d333d8ebd65bc5abd924981bc"
            "86229c3dfb659c3db0a87c3d154a36bdecb8a8bd17c298bcf36d27bdfbf3813d7d3f19bc5cf427bdefb6d8bdf82533bdb8b2833dc82fccbd"
            "7807f33d9cd5303da1579cbd87ba24beab4b63bdfdaae9bdae49853dbb3b853d9f83e0bd52786fbeb0f4f33dd11df3bd494609bd2da0643c"
            "6506a8bd8a25afbd0bd4c7bdc418acbc373a7d3d6678d33da0b3813d19c7073e2147663d6c7cae3cdd83d0bcc3aed13c10c2eb3ba68ba23d"
            "e35f6fbd92f6623d3fa7fcbdf90daebdc4592abd1d20d63d0eb6b93ecd29eabcd0dd76bd2c70133dca0dde3b854b37bdcfdad0bd27f8e3ba"
            "33f4bcbad7d3843c2249debd353ee1bd312f43bceebf6bbd7e70ae3b7681d73c4bfc56bd13a601be61e21dbde028eb3c4586a8bd2fc3cbbb"
            "2210ebbd58ff06be046ae33d3d65c2bdde8a70bd3e9e57bba2e985bdcb5300be01e3a9bdf6898cbc9310503d4ceff2bea6cce3bd4a6b41be"
            "edaeac3dfd91c0bd4a5cdebdb92e2bbe5581813d7d4214bde583b0bd86be4bbd849e5dbde2775ebc144a46bdaf67a33d7d80ab3b67673ebe"
            "574cb63ddc13373c58ff05be0f5eacbc56a8c5bd707c743c677b44bc607fa4bdf9bd8e3d86a2413ce5cb8c3cc4cb313dc64eb2bcc795703b"
            "c89fb73d82de133d51c265bd382590bd9de0babc2e61cdbd1db3b73d420fe5bd76d6d5bd8f7114bd81980ebd9f3098bde61beabc766482bd"
            "1a1be9bd7d71b23d0cd3073d9194f63de493d83d8ff35f3e91dc1a3e8d3051bdb003a93d93b3a5bdb81692bed31b0cbd3a25b3bde1ddd1bc"
            "4695e0bc4efffd3c3228fc3db8a0443d404e103e008676ba2ebce4bde45fb8bc6102e7bbcb4ef53c49cd8fbd73b866bdc94aba3d26aefe3c"
            "51a7003e2df628bef28009bd6e79d3bcf40ef03b66d4adbddf3f7fbd10d5c43dfd1483bc9630cdbd1493ba3d11673b3d4f1416bc2a2e2d3e"
            "04a9e63dc976883cf91045bde75240bc2b25a0bbf853ec3b088efc3c79f8e2bc694657bd855c8abd7037c1bd71d3853d2cd5943dfae2aabd"
            "bb010fbdb96f943d5e91093e8f43163d7866323df3745e3c18ea07bc9c249dbd942b2d3b67b4323eca3aa63d7f4137bbe63331bd9140d5bd"
            "7e23793d54a00dba9651353cbfb7503d716c8a3a2a5788bd859d263dfbbde63cd6b4e53c97dfa9bd83c3d43bcdf4c83b1d640fbe4346ff3d"
            "ced60abdc683a3bbf2e0eabdc9d5d23ba16e843da5a95ebeab655b3df025f93b7b9576bd8182873d02efcebcf4c7d4bd8a3a8d3dac81a43d"
            "842b0d3e8bf5733ddfc86fbedf42073eda39093dd9bbc3bdc574353dc33533bddbd54d3e3436adbdbb1a9f3dcf9626bd3d7bacbd02e9b5bd"
            "96355c3d49b891bb316f60bdcdbdb63d74884d3d5872f73ca7014d3d0286a13c1941853d2d09273d0188ae3d8ae99fbc7395343c635cab3c"
            "734941bd9f63aebdb651d33d27a7023bd0bd96384d10d33d"
        ),
        "<f4",
    ).reshape((72, 24)),
    np.frombuffer(
        bytes.fromhex(
            "082c2dbdef25d33da196debd21939a3cd493593c877fad3ea4df403efa4c98bebc1dbabdcabb013dce829fbdb69da53c75fbb73c2da36cbd"
            "3dc64a3d81b4933b7bbc253e56fb3abd1c885a3e35b1abbdc08fa3bdedf6b93da2ad5ebe4ef90a3e"
        ),
        "<f4",
    ).reshape((24,)),
    np.frombuffer(
        bytes.fromhex(
            "538b343d25663d3e5d968ebdcaf7d9bd8518c03d4344c8bd2dd5c7bae9dadfbee4c6acbd0377283ef8ebc63d0faa463d1eeccfbd8067b73d"
            "e7f5e53d7ab4b0bcfef1a8bd271404be1e486cbd1a75043e2e96743d3c3eef3d4e1869bc76a94bbd8363c5bca9633ebdbbbaf0bd9ecdbcbe"
            "4954c33bd1f64ebe595d5d3d335793bef69ebabdbb5283bd1a9d4f3cd1aa8e3d04570d3e561ffa3decbaf43d6fce70bd54909b3bf1cead3d"
            "2f65d23c2c701f3e691b223c0cd7fcbb1545013dde7994bd2d670fbd02da9d3d650c8ebcdfffda3c5b15a6bd25fd4cbec5af88bd621b2abe"
            "b72dbfbdc963fabd0fb723be4f70273d4bbf293e4fd6013c7f1212bddc16e93c6490363c96c8b0bd6312f33d2cf5e03dd264bfbdacc074bd"
            "698df3bd0f5a0bbd7d4d973c554ee2bd350d49bdae5e1dbd6faf3fbc7e7485bd2c86e2bc72cc013e6465373df64638bd85f17cbdee8a2f3d"
            "78f32d3e1e34c43dce9b8b3d75660abdebde00bee94fc23d29e16f3d4f61ff3c440f193b1768263c800df6bc8ad95a3dd90ffdbcc3e61db9"
            "5eadb5bd06ebe13dd37b0ebda6aea5bca90aed3b70a6acbd793d16bc0af1483e948150be6c6ff23dc6febebd8096863d1f28be3dace9cc3c"
            "e4b9fabd393926be90613d3ed761f63d42d79b3c2d32653d0b8f803db7b9433dc7950bbe62d2133d32b3ffbc39e59f3eb20e39bd637d793e"
            "8a0602bdfe6275bdea0fe0bdd166cf3dc147183df709f3bcf74cdcbd8efdffbcb334693ed6f5e3bcaace2a3dec6cd8bd7aae753b14e2fbba"
            "b76209be0a5c4f3e32b5893d46c7aa3dd7a002bc4059173eb202f8bc02f1523d087f08bc1a7b1f3e49746cbd7fa2cbbe9e7a24bc11ab613e"
            "134ae83c9fecdf3dc0ae2cbdb41617be60c04ebc84814c3d3cd2eabd326e87bea5badcbc71156f3c66cf84bd2f44623d0e2fbabd8b25b4bd"
            "7c2941bd643431bdf9639f3cbff397bee34387bd42329a3d2084dbbd43377fbd164a4dbd4cbacbbe94e23b3ee148153df02be43df8713d3d"
            "199098be86e5a1bdc8d5c5bdebf2c53ad669c7be44b09abe223cc6bdccf1ffbd46afcabeeed272bde195edbd4cd1653a1054d03c695d53bd"
            "cd77a6bdcf33743d077325bc9bda413e2a12c93a38f670bd5ddd953b0e15f63c1f78b33c820b1b3d637e183e09e214bd4107ecbdd7e59a3b"
            "6409df3b6560023e2a5f0dbdd7e7923d22adc1ba34b9a93d265d1d3d98971ebeea32b1bd47ab8bbea639c3bdd66017be2a85b6bdee122f3c"
            "24614bbd6a7101bc38a804bed0b456bd19f00f3eb599383e37d734bd977ef3bdd37a1c3d77b1ff3da00fad3dc1a341bbee1882bd4d7913bc"
            "f6451bbd98dffdbd4ea928bddbc7073ee0f9c5bda7e3c1be6e575bbd3f9fa9bd3ae435bc523fb5be5acbc8bd4998e63dd90b19bd47dee03d"
            "f53b423d0db2d43d981baa3dd6d9223c668fcbbd99ed6d3d531bd43dc65f093d5b71913d61a85d3d624d553dc17b543d82a48abd1f97043e"
            "1cdfdfbd3fd31d3dc10d4fbd70b134be9f9e213d0080d1bef222b0bd7a87053e30d304bef27c95bd8b23f7bdae277d3c4fbfe53c21cdbcbd"
            "fca5a5ba344b5dbeedf1603dd4fc59bd5b65c83bd7273b3cf77a03bdba08ffbdaf3bedbd090de93dd47612be8df886bdb27dcdbddb3a96be"
            "9f4274bd5e8608bfa7af58bdcd59013e5e73cd3ca8fc6e3df217de3c00cd8c3df60384bdf6ed103c6a29563d8949f3bd1aa08abdf90f943d"
            "a405873dbcbb21b9ecfd7f3d43ffa2bda646cdbc36fdba3d8300b4bdcbb8e1bef789f4bda59dd4bdcfd906bd13f253bd7def3bbc1bad803d"
            "d232a13dd2bb5d3dde07953d7d0bc0bd20640fbe79ceaebc5a95b5bd9edc37be8a4e0bbe6cd5a0bcbb53743cefc577bd6da889bd1d061fbd"
            "76b0a0bdb5fa4c3d8a39a8bc96fc7a3e41f446bdd6aa5ebeab59e83c89539ebec36bd6bd9394d33dcf4eb3bd875645bd598a76bd68520dbe"
            "d93ea1bda9dfafbcb1e007befa9f1abe0718c33dbfaca33db96b21bb7a6ebebc91ea52bdc5d956bd5d6fc43c16c6f73dd9993cbd8e420abf"
            "0630913c9f50f5bd90cc68bdda5f0c3cc2ab5cbd8a6e733c6d768abdb3f9093e6fa108be9e6ba63db0b6583dda482c3d03a577bd0d3430be"
            "dd383abc01a9ab3ea4a2a13dee54a03c8966a5bd31d3d3bcfd3e113dff84b63e68f9e33b7e2afc3ef698cfbcab4361bd6f5515bd07acb5bd"
            "a39174bd9095733ef23291bead19603e80928bbdd2cdbc3de51c5d3cf4737abdd2ed19bc948329be11c75a3d072d083f55cf0a3d2820dabc"
            "b8bc0a3d4a02113cc0b9903c19e8f9bd1dde8abd5270c8bd798b86bd5a1a0d3e0c69babd68b3f53e3ddb1ebe95ccaabe1f89fc3c94996bbe"
            "e94d5fbe3c28c6bd679681bee4e5e53c0efff8bd71283a3e88bbeabee6fc94bed2628abda4a224beac5589be9aa2f6bd0fce1ebd6fbb21bd"
            "8f4f9cbd88fed4bdb6c79abdb47947be1f2986bc27805bbd8aa18f3bd0baa5bdcae398bd1b449abd6e2eaf3c272fc33c0e13bb3d02501bbc"
            "ecf8953dc15af23c76fb26bc2fdeeebdfc7cedbdbee1bfbce8417abd4c7d413d85bb42bd2e820d3eb7df1c3cf6b6813ecd6ba83dc492bd3d"
            "ee3710bcec04f0bd9a0aa03bb612693e8ce6743c104b25bd34f4db3d44654bbd15d81bbe9ae697bbbd4fb23c95deb43c7b773c3e5a5970be"
            "5337bd3d515d8dbd9993d1bddda9e7bd6334ebbc464186bc4716ea3b72302c3de2fc8a3d32a5e0bd4369a2bdc98f26be75aa25beb7c56a3d"
            "bbb106bd71e1debd62092bbef74083bd86ffce3de71cbb3c0195a4bdaf9992bdf62c41bdad1c6a3d06d5113db54cc93b1b976fbd9508ebbd"
            "3354d6bcc412aebddf8580bd4e8f003ec503583d915116bddbc4f5bd55be38be6aa1c6bd9de6913c39bffd3d7a660b3ea80a133cf86ca33d"
            "9c2b403dd28e28bd8780aa3d187072bcf55bacbc64bde83d1ba796bdf5568abd309d9c3bbceb57bdf06785bd181904bdde2e623df58c8d3c"
            "500cbabd0446cfbe151f913b539c7e3ea0b6d6bc2427003d53f2b3bd0bd147bdb42fa5bd2cd8df3c8a4281bd948cb23d15ea2cbdb21caf3d"
            "e0a1dcbd42f8613d7d8e173e244e5fbd82de3fbc2b8d323d1ae92c3dcdb019bdb7b8f5bbbd0980bc50e23abd66fe6dbc965fd0bddbb38cbd"
            "b93ebfbd1a7ff93d929786bc3968f83d15c095bdcd47583def47c2bacf1497bd02e2b43ddb6999bd6553d93da730ad3c6c0b57bd14170c3e"
            "9449183e2f7ec4bdd2fd6d3cb43af63d7be49f3dc3559d3c3dfdcb3d0e013f3db473853c0ba1ca3b2a23b03c7a8054bdd0ecb03d105ca23d"
            "24f72bbd0b24d1bde8aeae3d20ea2cbde80ccabd148a2d3d2899ccbc9772e33d2fcf6abdb18776bca5c7a23ddf5086bd29cb7fbdb70984bc"
            "b14ed7bd1b7b8bbdcfecfabc7097963bc411293d07d7d83d0a300fbe04148bbdf3ac113ea9f6b1bcd003273eefca0b3d5c467a3deef1dfbd"
            "8572f9bd6220513d8bcd553dcfd5a6bc3502483aebf7afbdf13486bd8550fc3caf04f1bd4703febc7a5d753d5446babdb7a3dabddb0af8bd"
            "ffefcebda8661ebead56403d46923e3d3a6acabd7d38793d5f26d73dc94e793d270682bdfbe1d33aa453bbbd7f9523be5865233eab2e4dbc"
            "69ec873db4f8853d3805f4bb6ea1d1bdeb8d98bd18caacbd014c53bc27ab933cf06890bd3c8982ba47a20e3d1522f1bc7e57bfbd5a6d92bd"
            "89298dbdcb948f3d269fe13cbe3a193dae24673de735953cd23dc1bd5ea8913d6237a93dc936f03a160d573cbc95cc3d2230b13cb45518bd"
            "34757e3d6f5e9abc0812e63c8107b5bd3a1ba0bdd06e1c3e307a9bbd2b3f543d7ed00dbe7d86b13d8abc7e3dd001f53d00e944bd827564bd"
            "33196a3dc7882a3d4616bebdb6adcc3da289b63c89bd97bcbf4a37bc45e7e6bbd715be3cdd00a33c155a97bd93bdee3db0f2cbbce59e123e"
            "bd57b5bdd148d73e5892a4bd3ef5c2bd8d74aebda995bbbc474ea4bcc9a20cbccca657be89f878bd990136bd76f13b3d542302be5d3b1fbe"
            "cff84d3c2e9a58bcad7165bdf5e70e3dfcdcabbd00ef3dbd9b0d7dbd381d73bd764407bdedab5b3b2bc7a8bda686333da3fd7a3d7421b53a"
            "e2990dbeaefaa9bc8572af3d21ca3a3df054f73dc4afd3bdbecc1bbd9e36dc3cdafe5e3c3b1d9dbd1566693dd9baa33dd224aebd1fa2ce3c"
            "73f4af3c9f997b3d811bdcbcb1f83ebcba390bbef337a63d8e18f6bd08a0133ce7ea47bdda89133e674f95bd430db2bded5379bd827700bd"
            "3eaf0dbdb0f4a33dc7e5bfbd2fd1a3bd6a48f1bd1acdfd3dac1552be0d5c713c92f1493c79c20cbec60d69beae6cbdbd03d8bf3d0eedc6bd"
            "3137c3bd1fbea8bd6b49973d8f9c3a3db866823d09c3fbbcdc2104be84c0083e3122563c0f3a2bbbb6e4ba3d088353bc7bdc13bd86fa9c3d"
            "a6f6ffbd9e709f3dcc789ebc053eba3cf0d4f3bda722a5bb7a534d3d4a81c5bda426233d8f07a03d186008bea9fbe53c31599f3dd036e7bd"
            "b10f583dd8e1cd3c96d31ebd5dd14abd71fca23c05243cbd53bc983d315934bdcd0123bd74763cbd892ec5bd166cae3cd12e78bdba61953d"
            "2898e2bc96ed743df747633d4ff384bde1c336baed0ac43da06c1f3db31b9fbcc00e033c4179153dda66e4bd080f273da5e807bdccc90b3e"
            "768c273e85e948bb5fb1803d4495e53c9eb76b3d3f6a8e3c4b8194bdb8a52cbc5caa27bd0e56e03d9ce4a93d922052bdb7eb8b3d53a086bd"
            "49af28bdc5bb4c3c731701be9b20c23b0730e6bd5496d4bc1fe0d4bdf284143e0a4ea73dd88d9a3cc93b273da1038a3cd4e78e3d8a58733c"
            "2344953db179f4bbd438ec3b7a10c93dbe9e6dbcda71bb3c7416a7bc85e75b3c4ce9d5bdd0520cbd2c2afcbc6b3e90bd9447463da48fd2bd"
            "da7af0bcec8a12be6b43abbdfa1035bd583009bd26372d3d2d59983d4fce893d8982783dd822a5bd00b7f2bdba91f8bce94c76bd06a7bd3d"
            "71dee63c9242c23d542bb1bd9ae4e3bb063fd7bdd9aea53df202e93cd0d2edbdfa68e4bd99a98fbbe932163dd30c8dbc5129a63caf98dc3d"
            "4dfdd73b561646bdcf82f73ddbf4b13c34686d3dbdfa6abdde87ecbd159e7a3dbc4804bda4b1e6bc0a475fbd952c03bdd4189abd831c8c3d"
            "7876aabd72f1833db2fa81bd19c76cbdfff440bcad3addbddaefa03d35650a3d09fc4f3dbcd60fbd75da15bdf90a863c0ec1563c8cb0a53d"
            "0ae7e63d8cc2a6bca0fee8bc8163ffbca5ce61bb97d8efbb5303003e95624e3c09bd8b3dd1a380bd0699283d21d1eebcd9a0f7bd8b6d57bd"
            "bacedebd310d803d2a2f6fbd2362f7bdd7fd8fbd795b133d67c16bbce2de463d7a240c3df8199cbc99e41d3ec044513cc82b5ebda64569bc"
            "30db75bcd24cda3cdba942bd7d993e3d124dd93d848dfabc5b120ebe538701bde5b0cdbbea6612bcd521ebbd55ae263eda13533dbe42483e"
            "2576873d2c66bdbe25ada7bd43dbeabd5ad5aa3d22112f3ec9f93a3eec0f8cbd6981b43c8da2cf3c841203be53263a3d9ca32dbce2be963c"
            "1a11ac3ccdd35c3e2da82b3b7351ae3dd0a4173d3cc0dfbdc0ba05be3f32303a706efebc3e42a33983bab4bd4f58ce3d5a6739bc969265be"
            "4d3b87be02a4edbd339cb7bd70a9a03cd57e18be1a2b91bdf9ad803d1eac933d4b479cbe8001c5bde16df93cb39f34bef7ac87bde1fbc0bd"
            "d5f81abdc843863de9a4d6bc4db598bcfb6025bd0389763d40ffe53b51bfeb3cd71c89bdddc3abbd75e0823c68b3173d9adc0b3e6f01e83d"
            "1b358f3cc91bb5bdbf49e4bddd8d8c3d9a24af3d25ccbdbdd177a2bd0cd7153d3d8c4c3d7d8bb8bb03031a3db3f1d9bc1883813dd122b33d"
            "fd47153d8dce8a3c76b8233dbae69b3c0ae2553df732353dd0e3f13d2c0b10bd9c19633d529f34bda5d2ab3d554ffc3cbbf9e7bd4b56cf3d"
            "6968083e3ab90c3d8fc3e7bd03c041bbf2c9c8bce184dd3bb5ce96bc4766a53d92ca4ebc24ae173b13e2ad3cc89b1e3e4ffb9f3d7fa3983c"
            "23e4f43b5fe88f3dcbe1033e99bda03d8577cb3d70b35a3c54f2b33d173732bb7c059f3daa1146bb4f08abbd12d6bdbc71d99d3d1ac9a33d"
            "52e8b43d04794dbd2cedf8bc8412153d21c4b23d8c4a443e45b3f5bdfe41993d405b2f3d9626dfbcadfa003d71f7ce3d54d5553c4f5bd83d"
            "2b8c1e3efaa1c43cb411ae3d9a7e043d6b5e663df3d618bd9ac18d3d714ebdbddf99a93dd7feb13dcd95dd3d343f703c95b901be9d0dc4bd"
            "2e8be1bc53a41bbea5f2743dddff63be0776f4bcdd3a9e3d6f7e63bdf3ed853cbdb6903dd5a56fbd7a0f053eb7f9023d235661bdc305453d"
            "7bd4f3bdf9a0a6bdf19502bc020c06bdfd77013e542fb23d9223573c451f3abc8d175b3df4dbec3d81f46cbd4afb54bcb46743bdb27e473e"
            "736400bde2b2443dfa84693c2c70203d873c70bdefb390bd08ab1dbdd43982bd9846993ddb9ba63ca9745cbd5bb1223d041719bd0a2e3a3d"
            "39baf9bda5b0d13d6677c63cd48d753db3c3f5bd90912e3dc75af9bd60acc23cc213b7bd11ea473d4296debd8bca913d5ab9573c03c3713c"
            "9c292b3ea99b9a3d09b21a3d7ff9fa3c95e53bbdaa1fbe3dd20909be144b1c3ee8d9bf3c5b60cd3cbaf0cebdd0f7a73d3aebacbdbff3c8bd"
            "df3901be70817e3c8daf91bc6e7441bd9079c03cb7f97b3d64fbc63c6b685e3ded61b2bd8391a5bca004743db162563d135ec83bd41e88bd"
            "4135973dda5d8ebdee12983d55da1dbd0d54aa3d7ada213d8ff393bd8de08bbdabf2a63d4d23ba3de08da43c5f8807bd65a949bd620c45bd"
            "9cadf63ce01770be86c162bdbb2b6ebe34c4a23d90fe113eeae5203ee5f4a13d0bd61d3e924173bdd70aa23d8cba2fbde39a01bbaa9e7bbd"
            "cf28883ecc388a3d009ea5ba3f02023dfdb8abbc853c863c5cc5ae3c15d3e3bda823a3bdf29a4f3d6e9651bcbd94be3d2093e9bdd777473d"
            "9534b7bd43b56bbb6aff80bd5fc043bd4ee51bbd1dd6b33d3749203c5afcabbdc40c0dbc6dbea53bc708003a657a063d172662bce0ef8bbd"
            "48d5af3ded62e0bbbed9cebd6c880bbdb713b13c24f52ebe7d0f413df71c053e3f8eadbd1edf143e1757563d29d02abd537b833df68baa3d"
            "61c51a3dd02c92bdecd4dbbc5928833b8c75783a341e32bd89cec3bbbf2bf53b68e3363b35be9cbd5d60ce3d9f396cbdda53e5bb986283bb"
            "1e7794bbef8ac33dceac873d9d09b63e1752f9bddee895bdebb6e0bd0ce5b3bda27505be53f74bbd35fd28beeae019bea2f5e7bd3247c43c"
            "e0b87dbc5a21983da10b11bdd9405d3dd6982cbe7b07b13cfc6dc4bd8065cbbd996386bcd9bbc7bca35eb4bb9adc5d3dc611b5bd9320d23c"
            "aa44aabd1d2643bdbb9a1bbd2bcfd43d1f51123c011752bdacd0193ef0fe403d1f9c243de583113cd358f8bdb6c8d03d9e7b82bcbbfc083d"
            "74be84bc4da57abdaa44a3bdc7ce82bcdba4a0bda6b26f3da0e6353da944f33d0ca3c8bd0ca75d3c7fdb9bbdeb27bbbd9ea508bca10b34bb"
            "980de0bd718fe7bcb6d6a1bd9f36c83cf7a72ebd53200dbeb04571bcae9476be718f44be2c67923d490e2f3d520ac4bd02cb62bdcea0e0bd"
            "f19ba9bd3728283cef88b6bc8e67323db40adf3b70ecf53dcd16093d6e49213e7990333d68f9dcbddc7883bd7a14f63dbcb12e3d3592873c"
            "8eea583d747923bd2be12a3d266e2c3d4926a4bd480d1bbd627c81bd7083dabbad32c43d40f088bd850f54bda4e11cbd091735bc5e1ce8bc"
            "acff8bbd0a2299bb36e96ebd10eb2a3e3d47aebdfca256bd6a42223e4033ff3c0ac2013de63ffc3d7c5ccabc38621ebdf39df5bdb945c8bc"
            "f6b38d3da47babbdbd0378bdae82fe3ca0d4803dc5ef55bd344d583d71684c3c47ab9fbddc6b21be319072bb49082c3d588b01bdda7a2d3e"
            "162fbcbd2b49713c8a69fe3df6bd493d4bf27c3da59af5bcec8c943dd1551fbdfcadaa3c237cb93d27d886bc930668bc9968863d5bd247bd"
            "e451e73d97f80abde5d5063d1215d93afc2e30bd86bd2dbe6eaeecbd0c0eb83cc09a8ebb4cc6353e51f4483d7eb05cbc577e9dbc6027983d"
            "8a8a813de26a323da7a88dbc79d0a0bc503a843d5625d53b17fd3cbc27289fbc5c2db1bd3f2f783d9ada3bbd9a18d8bce86fd3bd4e91853d"
            "328fe43cc7c81cbecaf8d3bc040c753d95e0b3bd83e28f3df4ca143c5c48b9bc97b5163e4e81493c7185ec3c7b18d13cb41b363b05e5ae3d"
            "b13b153c24e0053d1621323d6f6a26bab2bf86bbddcf9c3d459e9c3c7134dbbc3f12b7bc0021d7bde33cbdbd1bca01be0c0bb7bb52fa863c"
            "cf1d8e3b895fb83d9b27a33df54f7fbdf2061dbbbfdeeabcfc466f3dc75daf3cf47e35bdace4323d59a9943d7bdeadbc3a88bcbcfc07abbc"
            "e186ef3cbba3f83c9671c2bd3d1dbe3d555bb8bd6b696fbd8d0366bdb51814bed77894bc709cfc3d9388e2bd74ee813ea765813d2cfff83c"
            "40ae0b3e845dfe3d7048bb3c3ea341bdf110333d2ab5bebd2a2bf9bd2dc23f3ccdb5e73d500ba0bd16639fbdf76f383daeaf9bbc080cf1bd"
            "42a1843d5a743bbcdb768c3cfde753bda7ce813d075193bcbee72a3db4b491bd7073103d013f94bcf81c5dbc042df0bcca9eaf3de1d3babc"
            "1af6f2bcdd259cbd5ca5bebddfce993c9a9130bdbdf20a3d6b1ed5bdb481083bb0b3cb3dc82cb93db543a9bd38d8a3bdc59effbd421f003d"
            "ee03fcbc4a3e4ebd7ad0593c44ff51be82ac3dbdaefcecbd30d64ebc79130b3a2c72133e0da7c23d4c17403cf01192bc63b9e8bda52c063d"
            "e71b55be58a810be1367a8bdc9685b3d11b19cbe50ea00bba65d153d90f26cbaa87b4b3c96eb2e3d1014a4bd419fa3bd3a5d37bd21380abe"
            "98a5973d449686bdb98ec1be26aac4bd26d21ebe6f135abd719badbc2d81aebd1315aebd65343bbbc2f90ebe6dae903c7f79bd3d048f06be"
            "7f242ebeb1b2183be494383de6abf13c113fdcbdeee484bcbf508fbc39ed983dd1d2edbd34a5143ea8c920bd46b1b5bd8bbc013e783314bd"
            "7a543b3c0a59d63d2122283d5e1d973c2cc5b13c886b1b3d3023c4bbf1b4913c054574bde4a99e3d8cea7e3b498343bda97e15bdb2338a3a"
            "3aa63d3d475f87bd32eaccbdd032173b5698a4bd9f7d24bdf1a2803d3ceb99bc429d7e3dd9e85dbdc74f803d085c43bcb8272a3d6e21a63d"
            "f898adbd64018e3d93b12e3c9f05b33d1989c7bdd4a1c8bc3b8db3bbd123683da49e99bce7509bbd96d7edbde35fa3bd5115d6bdef90d4bc"
            "cecceb3c64ec193e6b1dba3c912aacbd75323f3d4680bbbc220f533c2c8b1dbdb441a7bdb53b0dbdd3b989bd7fe5acbcae811a3c9312133d"
            "0b50e9bdcc19fc3d445ff43d45c300bea42438bde7d58d3c8e3a07beebc408be80348b3d2b6a023d811c64bb4e2c213e588997bd2c0c41bd"
            "41050a3e20ca36bd15024e3a2ce5a73d9fb3443dc8ee2e3d5193403de7aaea3d0275b53d28a08abd4bbbd0bde17d983a3e3e8dbdbc6cb93c"
            "901335bdc2881abd2091d93be708b33c5d4f973c312fa1bdbe38af3d5597d9bb84a707bea86300bd68a099bdd504acbca22a07bc69bf8c3d"
            "dc4f66bd6982993dec4d7ebd472ee7bdfd2f163e0332b2bd270f423d85b3c63d45965fbd6d28b4bd7a2456bdd197e6bdddd520bd6f058fbc"
            "7a91033e6b0e5cbb4179e2bdb29b613ef3ab10be7210983dfbf7463d850d0a3d3f969ebd46a74f3dc7c3a9bd5028823c152f06bea0b87bbb"
            "9091f33ccb354a3dbcd2e9bd9dc88ebd7adeef3d32c31cbd"
        ),
        "<f4",
    ).reshape((72, 24)),
    np.frombuffer(
        bytes.fromhex(
            "027c3cbb1f50533d54f5e3bd80cce4bc4817d4bcb8f13c3e28f6583d0120a4bdec82f73d9b00483dfbe3203d0575583e3833043e9e90df3d"
            "f5c8c0bcf35b703c6a39bdbac4fe04be1cb8c23da3b2b63d05a3f8bdc42940bde6ca2c3e4aa18abd"
        ),
        "<f4",
    ).reshape((24,)),
    np.frombuffer(
        bytes.fromhex(
            "9d3f60bc7b5ee83d713908be859020bdcc1db03d3e7504be9655243da91e813ddc1480bd6aa4943d5c609ebd9cfe193e440e9a3d11fd52bd"
            "7659193e5846f13cab15dd3d01bc013d64254e3e638923bdb2766dbce8351e3d180e653c14dd8abd375ecabd91c63f3dce2fe73cf1c600be"
            "a3075cbcf0db00be1e69e4bd430acdbef39d94bda893013ec4a3c3bdd5d92d3e963825bcdc0a513de11430bdaf75913c055dc2bd3d9685bd"
            "3e9ade3e048cbb3db574ce3d6528a33dd2787ebdda8be9bdba254fbc3492903da537bdbd384b8e3db956bdbdb941fc3c231d963b6d4000bf"
            "15e083bd03fe14bb691dedbd2ba0f13b87ac823e02233c3ecf098a3dd73f823d0b1258be942a673dc6ebec3deb7de93d2520a7bed043cb3c"
            "4738653d90fc2cbee0b2ddbda2e3d0bd1fab8fbdd9a2d4bd71fa76bd97c1953dd957cabc3200cd3e0952a03d3a788e3c9342f6bc0f5241bc"
            "2d0edc3c4501073e6cceb03c54e8953c4e7cfdbda31e263dba9904bf9033c0bdf8978cbd4405823b5db9ce3c3b2a88bd1227dcbc74b4ec3d"
            "5551fa3ca99095bdda09e23cfb3194bd393596bcbb23b83e2d2e43bd06edcb3cd062ad3d0bd7c63ddd87973dfeb7c23d5da6843e3c2f8ebd"
            "6ff06c3c24009b3d1c0a223f6a3ee53dd279ea3cd498ddbc14dd7d3da067a93cfeaeaebddd0975bdc6ecd3bd7d4098bc41e06b3ce6682b3d"
            "30ac843ddba94bbeb53dd83cb358a8bd868d0abdf0ce98bed98075be91fa273e571a2e3e9fab48bdd5c9893e6fa25b3d7e6225bf0318603e"
            "06a58ebd9f68bdbdee5040bead24833ea97d11bd44c45d3d3241113daf54fdbda9ced73b2ac7cdbdfa35c8bdfa6d6dbca0209c3d054fa63d"
            "108c503d8f9da03bea9bd2bd1ab8043dd22119bcbe392f3d077da53dadcd223b06b8a33e390f05be38a3c13ce838603bc2eee6bd602682bd"
            "01ee65bc4ecdd53d4859103de24dd6bd158a7a3dad0692bd4821823eee0794be4c442bbdba4be8be8c1520bdc91a29be37f1773d25c58bbc"
            "b04ab0be084708be04bc0b3e4365c53ca0691bbf516953bc9bd2173b8b818c3da760843d3d501e3d0c644a3dfbd5e6bdf1988fbdce86ebbb"
            "6e0700be6da5f6bc64b8583ca048263f071dd6bd6facf33d2e499f3d73fd1a3d196c503e11e8d63d274e2b3e9d5e223d8b64333dede0a2bc"
            "2c72873db5dc46bc93ae31bd8633b8bc4206693eec52b3bdcd7fdcbbfeb3c8bd2e69ffbdae86a43dbf4d8abdfca1b7bd2ca38cbd909bd83d"
            "10748abd44a436bc9ec7e6bd004a733db6167d3d675e903dc64c3f3dd0e90d3d01f9e43c71bfa73c084d3dbe22b8dc3cc079cebda6a05f3d"
            "b73c553d4a710cbe5e51dcbd3732b13cea41d5bd1b8a88ba2ea55dbde29428bd1b4e543d6c0161be9fa08abd8d5a75bd237e54bd42b49b3d"
            "615100bc594f923dfc9061bcd97420bd087de6baa40557bde851c63e3d30d83d4a21b23dff38d83d7a18ccbbce8ce73c00d508bed266093e"
            "2e9c91bc57ab763c0da494bd43f811bd6e0dcebcb908123c2d3908bc2653fd3ca347283d54c49c3deabb38bd62527f3dfee0c73d011196bb"
            "47ea7fbcfea3923d3dd3d73e1f8c783df953da3c28ff103e6f68143d4fd4a9bd4befb93c323b9d3cba43b53d09d1b7bda472943d42498ebc"
            "637e00b9dd79c9be80222c3cfc8c623c86c98c3de3abf13d11536ebd299f143ecd5200bc3a9bd2bd7d852dbb64d62ebd4347033b973d31bd"
            "afe4bc3d12fe8fbc69feb9bd0e9aa9bc84b3c0bd149cc0bb4211a7bd95c1aa3b1c5b873dd81ffe3c4da8213d898e85bdd0ce5fbdfdb9ca3d"
            "44036e3d320ca0bd9943133df279c83c90b483bdf5c64e3d3a9723be454b273d5620203eac361dbe2643ac3b0c00dd3d91fd0d3d23fea63b"
            "c17c06be63d1db3ca90a233d4c1192bca2bcf3bd0656e2bd5a4f32bef50c9c3d806443bd2ef3e53cd3af8a3d71b69c3c68b6d73d51d617bd"
            "d934af3d40b79ebdcdc75dbe56cf5abddbbb7ebb213882bc5140623d9ad4233db2561e3d1620593d27974a3dadcb40bdb4bec43c79d89bbd"
            "9196393d33e502bee74a393d7f0c9ebe64fb993d2b97183e41d2c3bdcf183b3db06eb5bd205cab3b5a17493cdbcdddbd6afbc1bddf04bf3d"
            "6da06f3f626e273ef0258bbc1e05c23dad3492bc3c54a5bd0d83aabd9b9f603eb1cbf5bc5e78523c15ab9dbd20546a3cd47cc93de9a243bf"
            "00b1203d061e013e276538bd9890c4bc65c356bb033b50be10c1fc3db8d1d63c715cafbeca62febd6bb3f83e13a4873ede0707be4fddb93e"
            "50ae5fbee81fd43d517d5a3d3447f23c5caf16bedb470ebb258f64bdffd5563d4d2d39bee054913d1b1c0dbebd31e4bdb656573bb80f1bbe"
            "5b711a3cca110ebef0b32abe90d0b33c4f7be0bd2b5b983b5bde0fbd9a8637bd0f9225bd826bd63d2878153d56d003b9552fa83d617b843d"
            "bce1ac3dbd689c3c6d6f913d512d23bbd06aec3cdc357c3e1664b8bd8744763db2dce3bd9af4b23d63fa1b3d599848bc49fd1b3c9ab4e6bd"
            "460683bda123173d60cec0bd5e27c43c5573d8bc60265ebd4cdc7bbc413b47bc21eb723dd9e804bdbc20cdbcc47ae2bdae21f63bea44633d"
            "af3792bd8c822bbfd1a7373d4fd44a3e0dee91bdd9d0053e84a9a6bd77f2b23c6339033e64191e3d191cfdbd122ab63dc2d4613eea8d703c"
            "2029b63cf067c2bd810a45bd7d62b4bda4dce3bdc9394abd0a30da3c0853343d14e3c0bdf0b32c3dcd12eabbdd3b82bd3693a6bd22e05d3d"
            "41fa40bd6a6e83bd2a090fbd2ef773bd64c01d3e318d03bdb9dffabd8326c1bd6d8f1ebb88f7103e528ab6bd9ab6023d27a506be0853373d"
            "fede933d8743593dc65f5dbc5e8dc5bd9833b6bd06e9b6bd22f3913db1e539be9a34f2bdbaa0053e783bf5bddb2f303e5987d3bd2fb1103e"
            "834abc3d5673583b7ceb1dbdd4b99cbd792f953e20bd9dbddd5747bcf5c31bbe3b7497bda678ca3c892977bd3e019bbd950a43bde5dc8cbd"
            "5dfb6cbd06ceb0bd6fc2b4bd4984c23cea6873bc80f8b23cdfdd02bd8de2353eab68083ecf8795bb769d8f3d7fd61dbdef30a6bee8d9aabd"
            "fb3b573e9b1911be44b3f43d84e535bd1a0a3dbe092b78be9510b1bd77215c3d78c9d0bdc18fa0bd83e810bc4f53a13c41363abd8915b33e"
            "4c2109be9b13413ec88638bd70540d3d37832dbd7df2b03d82e26c3e8dd1023ce47b763dbf2c59bcff10fc3e94b3f1bcaebc2a3d42f9c33d"
            "9e9fb73d01758abde207f4bce65ba3bcbcadd6bc4b4f10bd6ccd08bdc0d3dfbd6eaacc3d77dc2bbd049b0fbbf214113d582abfbd472db73c"
            "54aa79bb9f8a883d12f01bbd891434bc4365073b5371a23d1c981bbee044c43ca3ba063edcd0023eb8a8fbbc470068ba734e193d05369e3d"
            "8e9398bc3cda00be4f8ea73b7d09c33d09adccbdfa0f0ebdb610d6bcb7ab003d0cbda7bd5b67963b427cc7bbfe50513d0bb82abd3df3af3d"
            "7057253dc80504be6b624f3daeee833d2a88143cbff5703d4cbe0c3c7242d83bffe5333dd636363da59e50bd9a00963dc46ea4bd570b813d"
            "45af3d3dcb8981bde6549a3df578c9bca7a78f3d9dabdc3d4bd3593e794b073dd3141f3db37f603cf76872be60da89bc291c55beae66dfbd"
            "c808f13ccb188d3ab35a2fbc47aa20bef7ffbc3d90759cbd8004f7bab52a3e3ca4e099bd8d6f48bdecc86c3d418eda3e95b0cdbdcd41e5bc"
            "24af363bd259acbd4925bdbdb3e1d9bd5b0fcd3baf11f53b11309a3b9dd4343dde45f3bea2f5c63d35cd25be30f714bde89984bdd0a2093d"
            "faabe9bc69b6a53d21bb5a3d373cc1bdc583043d647a0c3d244e913da5684c3e4031f83ccb81b83d2f3da23d141b6bbd17de48bd6923dc3d"
            "00a80e3e3de37dbdb7172a3db393a83da22074bdd548963dd870693df45128bd9675fbbc29efa03c085d62bd685c40be2bc35a3c856cfa3c"
            "2b8dd23a14177a3d157904be0d989c3d5eadaebd9f47c3bd9d4ac03aa19bb1bd4b2e3cbea148f6bdaec0a33d52e646bdfda4153e4df541bd"
            "14c22fbd51c5303e7edcb03dc9bc4a3d074ca4befcb3003e0a5189bda68d343d43e0903d43b5b9bdfaaf943c463906be9eebffbdffd162be"
            "00c5a53dcc8af83dd8245fbdf776c13d0b59423c728e36bd6ccad53dbcd28f3dcf9144bd8ec993bc32cafcbd80572d3db3d41dbd5ea7923c"
            "1264c3bd2f0b4b3d9f1ae8bd2bcdcc3dfed8a3bcd2d5efbde5b3dcbd9a75e63af1c422bcbc9b513e0791433c455637be22f7ed3c94f686be"
            "3699273c1da4163d93982cbefa5a8abcaa85293d29100dbe6925653ef04adcbb4c16c73de9a5493dd4933e3eee4c4c3d91bc60bd12c60f3d"
            "6121da3b71fc613dfcca4b3c869e2f3dadf59d3df175af3eb88517bdcbc5903d6496e0bd9d1d87bd9d371dbdfe8bd93d9139123ee3a3c5bd"
            "b635a93d323b66bd4ee79dbee434edbdb977c8bd6d072e3d12009d3ddf9c66bd90bd56bd84743e3d5e93bd3cb70682bc3fdfde3b7dce133d"
            "a580ad3ded723cbe6b4a1abd7a69fcbc05f4d0bc252a463c8b863e3d996cc83d12de993d2d5b64bdc74d32bee5b5afbd6e6c85be809b66bd"
            "d1c4113c2d499bbc1981b4bc6f14d4bb38b4af3abb1aa6bc3ab5183cf2f765bd1859d1bca8dbf6bcde977ebd9c387ebc49afd8bd88deb03d"
            "cdf6d8bdd5e1563d81f8f93d199ef93dda4ed13cf38ad6bc41e5973ccc8a613d90a1d3be4d11a53d56ddee3d4909df3d2a5d66bd8bae7c3d"
            "516d67bdb0d709bdfedbe339ab3ee4bddfa2bfbd9cc6babb5747fb3cc4800bbbcf71a83d87ae99bd2255123c8e9ddebd3c4e363dc05000bd"
            "93f442bb20abd5bd9c76bb3c117e533da00755bed579203d078ee13daa723e3d99952abca1ec6b3d8a2c483bbfb3113c45fb99bda04727bb"
            "deb1ca38342bf1bd88b6b63db60e60becfcb493d7da03bbd6b867c3ce7c0b93dea28a53df8700bbda978a53ba035513d7d7b37bddfddd5bd"
            "53ffcabe6dbf4cbd4035063edbfc173eb8aa273ec8c22d3d6a32bf3d39f6f23d7db83b3d92f0643de277b93d61ad303d2249f83cf84e31bc"
            "c3c42a3db61543bd63165fbdc1fe123c93bdc53d6f1287bdcef8c43c839cd2bd323517bdb0fe01be469cf0bc8b53283dfab96a3d7f66703d"
            "40d819bc9de9dcbdf2e41cbd4bd9113d3490cdbd2edbe7bd3f02e5bc317daabcb53392bdecb751be341abc3d864cef3dc11a15bd24bf6cbc"
            "94f9303d4ce864bd52808d3d93a44abc4370ccbc2c359dbd72ed26bee81ac83c94d299bc6e2a8abd618b10bc3938e93dbb0e02be337f933c"
            "6be324bdf5cc1abd9a3ff8bd4bbd9abd0f2290bd1ade5dbed6b9273de440843d2bf1ab3db8e9053e4ce32b3ed06c2d3c1924c43ce15692bd"
            "a27553bcf891ac3d13349f3e496f7dbcd417e0baa5172d3defb32e3decefdfbd7bcb9bbc4496b9bd6f2b27bc970c253df630b73da58a01be"
            "0bb5c23b67e5d7bec70101be16dc173eb846403a4347a9bbaeae4abeef2b6ebd18ec183e359232bdec25e8bd9a7d98bc3feb5cbef084c63d"
            "5eef4c3eec69b23d3d633ebdac879a3d9b339fbb0c1f043db10e44bd8f3a02bd481020bd1fb511bef05088bded08af3eba70d83cbbd5c23b"
            "8ab177bb32f5fdbd207fad3caa9dbbbc06eda9bd46bf49bdfaee063d0db3e0bc5f7f6b3ec1930cbdbc7612bea684a6bdeef32c3e1e35e9bd"
            "b32ef83ca712d83d5a75a9bce1b83bbdfc88ab3da0750abd4d80f6bdb1c7b6bd60cfeabbf3df0d3d37795a3d8530143e72c893bd27a82c3c"
            "dfe1b5bdf0cc4b3d6b7126bdf865833d6f6e45be4402603b5f9c06bc35afe63dbbde243eac3de13bc7e1a0bdc3c1a5bd9e766fbd5cb276bd"
            "c391dbbd98aaafbd0b62423d3174b0bef94ecd3d0bbb073e43201ebd538dce3dcec4d33d5ef4a7bcc434c3bd29e6c13dc1e5b53ca2073b3c"
            "3ab261be04c8383dcf23de3c993761bba22d99bded860ebe1b91683d2c5e01bc2f1f2ebd43bbb9bd9bc5c13dea5e09be86f230bd15363cbe"
            "ed7b263c6225e43de0a8a7bb00b5df3d0af604be2f249b3c9ef2933dab2eb7bd9106953d6d2b01bdb76496bc6419b23c146a31bd5958bb3d"
            "281a4ebe59b9f1bda6e2ac3d8736e93d66b94b3d4d9280bd42e6f8bdf51208bdd45aa23d27820abde98135bd69de8b3d110a18bc0d7eca3d"
            "14c37cbd91d753bbb23c4c3d27aafc3c71b3adbd964516bde67056be27e3a73da254db3d9332f2bcb9d0893c3a12ce3c95c0bbbd9e84d6bb"
            "95cecd3cf943113dcea67cbdc5438f3c89d8263d7f55163d96b9f8bd6fd09c3c761e663d9442593ed80f423df3fd8b3b34f9993c0813c93d"
            "bbb81dbeed8bca3cda76953c2f6207beee5d01bc4e7a313ddd26223e23e11bbe6cc2b93ddfdf34bde40d1a3dc3bfd73b6f5645bd5cf8e03c"
            "5ed7203c63883f3ef823f5bd33a65d3d0df5fa3c3f5d873c3cc442bdca2db03dd884f43b650ad73d4344113ea361c6bc12de393d7733cc3c"
            "d4c79a3cb5f245bde8ccb8bd907a883d630e643d4dc792bc1c71d03d42c6ccbdb6e1b63d7b441d3dcc0ad1bcd674f53cc5e0d0bc2bb4063d"
            "f02ae33c9db617bc36341d3d0217033d340600bd6ce9873d2f370cbc817db5bd73ecd5be8ab023bd12eb65bd10aeba3d443cb6bd8e9def3d"
            "c379be3d7823913c0db9e8bd85c39e3d4fb3a43c522904be07b86e3d5b3d783b147ae9bd530893bd1741a83dfb9ae43c3c8688bda06318bd"
            "d79008bc9a193ebc08e79ebca183dbbdf472ccbeb8b6ee3c283aa53debe0f5bcedd9fdbcebece3bd60616ab9f5d126bd9db496bda75bb83c"
            "98b9963dc3e4cb3c94b42e3d1b5b04bedeafd4bd8ef8043eaca6cc3dfa6f57ba8675823da07f093e6b7d763d8aef46bdadac13bec66cd8bc"
            "c43e803c9630debd40180f3d3061003c04150a3d4a020cbec346aabdfcb762bd1ff733bc93a1aa3d59619dbd8c356d3de22c313dfe47653e"
            "b62f12bcf2e2603d3313613d7479003dab57a0bdf67e41bd020ee13d4bc308bd86990d3db6e02d3d6a3c34be79926abd62205ebc2a4d303d"
            "48a7b03ccb56913d2960cfbd273bd33de912643d30e4f9bd5000b33d94d601be14a4283d767e3f3e9fd1a4bdd970f33d33372a3bb8049c3b"
            "ed1a82bd2ff80e3e23e4cbbc7957da3c607d383ea208213d961414bdbe80303d3f8fad3d03c2b43d6e5b47bdd314da3d378cda3cd802ccbd"
            "2670473d1fe67e3d83aac9bd1041af3d2bbc2abd21ace03df71365bce140053d34f5b5bd441820bc2f9699bde37b95bddf54583cc69fa1bc"
            "8205693e7a6db3bd4f74f93dcedf6d3e70f1d03dfcf1f73db62471be1501863ec06b40bdc066c4bcb67e85bd28978dbd12b81d3deba580bd"
            "8abbeabd688abebdcfe0833d31b6873dc3ac7ebc0f31c53deeee06bed78078bd2b67223e5d4386bc5914c4bdeb8572bdd10069bd920b5dbc"
            "192692bd667e853d9979863b87bd983d30ebc2bd7804a13c6d2809bd3498e1bc2b3c803cf24290bc1ea209be6170603e9ea82dbefff209be"
            "47f147bdca4424be3cbc8c3d533f3e3d2e497fbd8e7398bc74c08a3d3db81cbcafe4893d316abf3b1e5af03d362fbd3cb746f03d8dd2413d"
            "826d2abdbd260ebea8bd14bcdbc2b83bb629cfbdb702ebbd9ff604bd2995b03e8e4bcdbdbc101e3d000ef7bc1de9c6bd927a943c6907b1bd"
            "d5e6c03c0ab2953d8cbd18bd496693bd13d4c23d144553bd49dcf3bc9090af3d2c42873dd2c2d63c9d7788bd3193e23ddcfbf1bc2e4a3fbd"
            "4e9c9fbd20d88abd68071abd5761cc3c9ffef23c93456dbc8426263d4eb4f63d7c90303badcc87bab10593bcc4c3573de65904bd746b7ebd"
            "d6ac82bd7610683d6edea63d5eab8a3deed76c3df5f6ca3c01f76b3c376b923c94941f3cf7eb823a86157abb2eb695bdc9f8a3bbe8ba573e"
            "55d0c8bd513c6dbcceb1ccbd0a40f2bd7b859fbd9f7e1b3e241b3dbde4df0d3dbe1f05bdc935eebdf3cadabe48c100bcd541b13d797d083e"
            "fd231dbecda2bfba0081a5bd2497d63da24dc73d12a398bd3090843db8cf9dbd7bb1873c33ac553c16533abddcd1b2bd2b619a3df1de10be"
            "314e9bbc9275dbbbff18f93c130130bdb8141e3eb2f265bdd46e70be0c74ba3ba1da1e3ef09822bcacf9dcbda4f5a5bd74c9e3bdc441b3bc"
            "ccf1323ce46ceabdfce5e7bd5aecc6bd2ee0a8bda4eeb0bdc5e2c73d87e5e33cb78ab43da3a200bd3efaf03dabcb413d0a8dd1bdd59ddb3c"
            "d2c7a0bcec0d0abd70ddd8be2bee103e8981063e8be32d3d0ec2f43d5ae5d1bdf205cbbd409bb9bbbd531b3de90947bccc7803be3f6e4bbd"
            "3baf02bd8e9e173e8dd4903cece3d13cb229663d4d6990bd47a9df3cc71794bde327a93d5952ccbd56f7adbc836003be45f5743cbc4c26bd"
            "11d273bd725319bc4eedf43dfe30a53c9b0bc5bb515baa3d281fa0bc3290993dd07a663df02aeabd1d0903bed484bd3d139679bd6848d7bc"
            "18473d3d450a9d3da31635bc129fc53dead851bd2e0cac3de10e13be1f7070bd9829683d701f94bd7c8773bda1bbbfbc8ac1873d0a21cdbd"
            "8d1c293d0958b8bcc5e66c3d303bffbd26c8c5bd9ba09fbdc99d8a3d0f91adbe311fdebb440b043d27d4773ba153333c9fc383bdb643123d"
            "4acc87bbcfa5e4bce39fcebc0eab97bd0f255e3ec1080e3d47aa7b3db7c68a3c5b68843d765405be9514683de3c528badb8bd4bc6fbcaebd"
            "8c12c53dade0d8bc525d2f3da68eaabecd04c2bd34d0533d7ac0c23d2fb750bd8f1c9abdaa4ea23c5aa3aa3d64f9b33cd04504bc634bae3d"
            "2d700f3e7423873d9b20343d629d063e8949f0bdcf31083e3f8fc9bdedc709bec06e0abd255429bd2a12abbcab5422be38c10bbecbc99d3e"
            "c6e2213d138e2c3c2cd7d53c1037fcbca25fab3de3405fbd30b695bdc8a6213d40d184bdc9980f3d33c32c3e52209ebd81fb1ebed6c8edbd"
            "5948393e7c45f3bc2c11b53c7d29afbdac91dc3cc846e13bc7208bbda657b4bd2add013c72a28f3dd470713caf45813cbf0cd9bd40e12a3d"
            "c197cf3d543e12bd69b143bdcb9ed8bcf6ba293dcbdae1bd01ae51bd7621033da08ff33d5f848e3df9c69c3bf6d0163dc5d95e3ded8d623d"
            "fba74cbd00a4c63c2f1493bd3f2adfbd8cbacebd1e4d9dbda11424bd1736083e739290bca55a81bd2c56143dfb23c03dfc64d93ce6f17a3d"
            "909c5d3cc7e54f3b9c3ce0beb5edb93bf7279d3d082dfa3c8b9070bd3e3ea6bc5a4382bda9136abd7e8f8cbde696a9bcbcff873dbe78d0bd"
            "92d9673c27140fbcd6ae4ebd4b81413d636f313d155caa3d2a189dbd3c03a3bb5016d5bcbbdc373d92ca48bb155f41bc72ab00bea8efeb3c"
            "3f54c93dad52053ec153f7bc3333b23d8f2d1abd447d0a3db826a63d50b842bdc9160a3b6f17ddbdc8e835bde0cf953cc0daa43c1ef95abb"
            "b1290abd17924abdc3beb23dc834823d49c85a3df5b23c3da4f8d139f8d1d3bd1724d1be404f933d17dc993dc117a43dc0458f3dca617ebd"
            "f7a9563d878fbe3dbe1f3a3db70a90bd36449d3ce54f5f3cc0d679bdc6d4353efd4e0b3d5d571dbcfc2a87bdf299a23dd94d0d3e8e99763d"
            "e719d1bd122285bddc7fbfbda725263d7d49f4bd33d76bbae8d630bc52078fbd7f523f3ec396f9bd5c41333c824853bb052d753c9d8c92bd"
            "9dd8223d081523bb7b54c4bd7d10cb3dc41116bd2506573c48be04bede567cbd9cc5383df72b3bbbe98d963dab561dbd19b7413ec913d6bd"
            "3176953c51bed4bc381512bbe25e973d67b98bbc9cedae3d"
        ),
        "<f4",
    ).reshape((72, 24)),
    np.frombuffer(
        bytes.fromhex(
            "0cfe843d95678d3da277263b529baebd2e44d2bc80992f3dcf3a673c3b1c9e3de34866bd4b3da03da44917bd6255043e27bc873d4616013e"
            "28ea2e3e25bd303ddc3a113e407fb6bd5f5b1f3e01591fbcea2dfdbc21501e3e687ab23d51fe4f3e"
        ),
        "<f4",
    ).reshape((24,)),
    np.frombuffer(
        bytes.fromhex(
            "7eb22cbee23a46bebe25abbd773cc3bcebc0423da7edf5bd81aff73de555ae3d907fe4bdcee894bd497770be14881fbe22423fbe491dc53c"
            "145a9ebc415dfcbdaf8580be9dd13dbde38e423db44b0a3e5a2890bc625c093d04cbd03da7e113bc2417c03de42999bc6640163ed04c08be"
            "d2844c3e43d44a3d6cb9183cca10c1bd3ec70abeb89088bedcd21c3d4d394c3c375d3e3e49b333bdb90afe3d0f4c2c3c0bf8833e6e9a38bd"
            "9a79013e7dedddbd4526c03c7c3e6dbea4582f3ed5d9b03d934bd5bc5b518cbe7f78dd3dfb9dbdbd46f0163ec5a1c2bc142c99bd4e3d223d"
            "3fbe8e3e89c7ae3e1ef0dc3da6b0203e530d45be9fb237bccd3c3dbda1fc4abd47c7f1bd1eeef8bcee67b5bd68b6523dd02842be1c918fbd"
            "9da1a33d720d9bbd774e45beb996c6bd7bf582befb2a36be7cf4b5bcc21e6d3c7322853d675ee0bd039e983d59ccc53cfdc5b8bee2ae83be"
            "61c720be14eab4be1053ae3d662fea3bba709dbd25c8b9bd051409be295797bee5e696bee500e7bde1735bbc33d8c93d114825bec2040a3d"
            "1e7298be750981bb4831edbd9ad4edbd9420bfbc2d4f8cbc0283cbbd532a5abdd5f3f4bded85afbd59b2bfbe307c87be329fb3bdf6ea053e"
            "3aff5ebebde474be17ddf83b91efb6bcfdc680bd79f682bd18e3b0bdae01893c6d99cbbd9dd7f53de55c3abe989da9bbb209e53b99ac4c3d"
            "fa5eaf3d99f7a5bc14114d3d9cf680bdbb7a883d661283bd2ec58d3ea49220be6d05153e0049143e0ca9e23d6911a73ef5e7113dfe98383e"
            "a73d14be62e4893db714cabd0be8a23c97c17abee44a15be3c3f2bbe612c91bdfd8178be82357dbdeb13aebb67430dbb3854fc3df6c91abe"
            "409d1cbdb5ac66be7b15b5bd05a219bebe2eb0bd52282c3d747b81bd493e823ddfad41be55de65bee218c6be792de8be5174d83d7127493d"
            "711630bddff921bebc681abd6cb529be5a6a59be8fe9bcbe27267bbdeaf202be5b2d87be6df1c7bbb1b952befcaccc3d4aae3bbcec414f3e"
            "66aa50bd4b4471bdca50d2bc3bc3dfbdc5e8dc3d965d8fbd76c2c13d45c1ffbdb3f4943d3288543d"
        ),
        "<f4",
    ).reshape((24, 8)),
    np.frombuffer(
        bytes.fromhex("0816b23cd6f58cbeeca41ebdea9cf6bdd75d07bd55ca94be9abb023e18c12d3d"), "<f4"
    ).reshape((8,)),
]


def decode(out):
    # Прямой и зеркальный прогнозы. При обмене сторон стакана знак меняется.
    left, right = np.split(out, 2, axis=-2)
    a = left[..., :6].reshape(*left.shape[:-1], 3, 2)
    b = right[..., :6].reshape(*right.shape[:-1], 3, 2)
    odds = np.exp(np.clip((a + b[..., ::-1]) * 0.5, -30, 30))
    prob = odds / (1 + odds.sum(-1, keepdims=True))
    edge = 35 * (left[..., 6:] - right[..., 6:])
    delta = 72 * (prob[..., 0] - prob[..., 1])
    return np.concatenate((edge, delta, prob[..., 0, :]), axis=-1)


def paired_view(values):
    rev = values.copy()
    rev[..., :SIGNED] *= -1
    return np.concatenate((values, rev), axis=-2)


def flow_step(x, state):
    x = paired_view(np.clip(x / NORM, -6, 6))
    x = np.maximum(0, x @ WEIGHTS[0] + WEIGHTS[1])
    zero = np.zeros_like(x)
    for k, d in enumerate(DILATIONS):
        queue = state["lag"][k]
        y = (
            np.frombuffer(bytes.fromhex(queue[-d]), "<f4").reshape(x.shape)
            if len(queue) >= d
            else zero
        )
        z = (
            np.frombuffer(bytes.fromhex(queue[0]), "<f4").reshape(x.shape)
            if len(queue) == 2 * d
            else zero
        )
        queue.append(x.tobytes().hex())
        if len(queue) > 2 * d:
            queue.pop(0)
        x = x + np.maximum(
            0, np.concatenate((x, y, z), -1) @ WEIGHTS[2 * k + 2] + WEIGHTS[2 * k + 3]
        )
    return decode(x @ WEIGHTS[-2] + WEIGHTS[-1])


# GRU и оценки действий
SCALE = np.frombuffer(
    bytes.fromhex(
        "09a8753f9f60093fcdcc4c3eb52eae3ecdcc4c3e4275023fcdcc4c3efdc29d3f12ef263fcdcc4c3e7ef4b33e6b3eaa3ecdcc4c3e4c158b3f"
        "b3d4563f27d19f3e985d0a3f3f99043fe4fc1a3fcdcc4c3ec7ab5a3ecdcc4c3e96e9293ff2296f3e9333683e54d1fb3ecdcc4c3eb26a853e"
        "883e3b3f9aeca33fb9524f3f2279d33e000040402d60633fef2e6d3fd346423f558c873fe425ed3f7c4fee3f"
    ),
    "<f4",
).reshape((39,))
VALUE = [
    np.frombuffer(
        bytes.fromhex(
            "10ab16bf1c5cab3d5459c1be2acc503c759af53d5e4089bf2416a6be1532afbd7bdc3e3ed0bc23bf1f73fc3ee8cd0abefa56ab3e40f81dbe"
            "e6d18f3e2139fcbe289ff63e9b7b66bdf6f650be99f86ebe6b16773d10f0063fdc2815be39a7843eed29023fd013383f7fedc73b514c05bf"
            "bcb304bedebd76bcb65fda3e24898fbe77ff58be59aa793e9e18563d4812f7bd2084223c77b5ebbe0a12923c17ea62bdf5bb5cbedfe15dbd"
            "2e00a23e77f2213d7bc70a3e049ff3bcd20eef3d2f8aacbef48ea33dd43b0e3d749592bd3bb98abe167574be5ff2993e0a4c4e3d9d72173e"
            "b860153e16a7653ebf8724bd2893b6be62fc563c703359be170e903ef3b73cbe5f7e563df34f823ef76beb3e3ed86d3e9288603e0594f43e"
            "102f00bf112832be303c70be5471023fb3e77d3e349796beb77e993eb9b58f3ea19b0bbea05f4cbec71101bfae8ec33de748c63ecd402dbf"
            "e7bc5fbe626e21bfc45404becf63e43ef1df0fbf34e92cbf732649bf93452f3ff6900c3f021827be21acbcbe95b8a43c56f3cebe0983163e"
            "72bd9fbe27f86abea3dd8dbeb4aff6bee56c31beac09a03dfc27053f8163a6be7f70123f52e751be19e4633e343b7cbde2cfb93e13acd13d"
            "a2478e3ed61b023ea051cfbe2c5d99befdb6233e6ce5163f831afbbd8265713d4754323ead19ad3e5628f0bcc69e84bef7625cbde43403be"
            "c4078c3e8a2490bda1172cbd0763cabd5dd18bbee3d807beea8f2fbe471163be8ccb17bb1a74bebd7b8dcfbdaea17abea0becd3d530b6fbd"
            "39e6183ef2c610bd9db7a6bdf2fae43d7775d43dcf66a3bc0f3dbcbd0d024d3d6db5073e7abd4fbd836aae3d8e48f4bdc5ed483dca6db33d"
            "64f3ee3a1e1264be0a487cbeea8ba8bda886473e04deb43c2a1e22be3450173d8ea1ff3cda9fb33d1ae7b9befe753a3edc91b83ea5411bbe"
            "2cbe87bd1a2c00bd9680313e6ca971bef98e26bd822588befbb75c3dd18f96bd4f0ceabdf5f327be73cf21bc5b011a3cee86e13edcf285bd"
            "013a113c56594fbebb1bc7beeae9133e7795c7bc9dd055bd2467b33dbe38f53c9cb023bdf49f733dc827f7bedde9bfbe8c8ade3ecb4a4c3d"
            "00bd953db51b423cbe0b4e3ebb97a43dab964abe1465833dd637e2bd2670773d8bfa053f5c26f83d784fce3d1efd803e8216e7bd877f4c3e"
            "7717a9bef09346bdcfeaa6bcc0b10b3e23ce82be2f4c1b3d725901bfac9c83be6d12d73d119ee53debf229bec4c5e93dd549413d061741be"
            "bb8a363e3efe86bd170e26beb6080c3e922e8fbe88c23b3dcf5210bea896ba3d60d2eb3dbf47cbbc4f8e8e3d710521beee03c3bd6ddf5ebb"
            "93064b3e3e05debcd069e43d6a66fd3dae70443e1cb4b6bd48826cbb261f83be2c1bbabdecfdb83d54933a3e78d500beafb080be6a76803d"
            "7531efbe68d1983edf0d9d3d818375be4909e7bd691771bd2781bebd7380a13e8eee683b19ac1fbe63a6e43cf5b4323c9170e83cbac054bd"
            "1b2cbebd5bf7d83dd03b663ccae84bbd9a80dd3d8ae7e6bd5c5b793dfe4f193ecd46cf3df2c58a3e7d0508be17d44cbd62b8913dabdae13d"
            "e8501abd3d16f3bd96f839beeda6e23c49c764be54b7083ec85b643e67be7d3d7582f9be05a27a3e88ef77be611c073e769d803d9d1fe3be"
            "36361c3efce2983ee4ca64bed3fd943d8829783c1763fb3d8bda373ec6070e3f9766143ee461813d690f9bbd98289a3d2ae4e9bec738f83e"
            "bf57ce3eb77ed1bcdaad003f59b5fe3e42199fbe846f40be47a6aa3d2f5e96bd16174b3e653dd9beb312d63da567d63ef56d873e22b4563b"
            "fcec6cbe41de2ebedb1a43bebf75bebe102f4ebd62dc803ec924d33d2f7696bdf89cc5bdefe351be12d9a3be3aaf033e21d593bd5a9d73be"
            "8518643ddec114bd4fc1bd3daf50573e244d56be7e82043d534f2ebd3c4b0fbedb5a49beccef82bd713188bde82ec53dd59eb5be6a05363e"
            "104e703effab23be9cdbca3cae66d8be151b8a3d4cbe72bddbf6eabcfee12d3e72988ebdcb0a523ebe0653bd6ffb4f3e1f728e3e8526ccbe"
            "caf10a3e26a538be9841e93d90a907bf4dcc793e8f24343e939e873e4bfd81bfe288e6be7b208e3d11ad66be4e79cfbe7e8d1b3e4ee5963e"
            "4241bfbee6fb99be0ed50dbff200953e327fe3be7976adbeb65b423f1834f93c918d0dbf80c410bf8d242a3ec78ed23ea2de603e89a9333e"
            "2e41e43c9777f13ebac3ae3ea3c64b3d21da263f31a70cbf82408f3ea07e36bf681f713e73cf573fb68a03bf7035eebe5b12f0be203cd13e"
            "5207363e3d1dcbbec516253e9f2af5be51783ebe4bb589be525566bed893123d865470bea4df44be67b7133eec126d3e0fa65bbe8e0d3e3d"
            "5097143e6c79d03dfde56e3d60be273ef3969ebdae69ef3d5e38893e34319c3e634268be5f4da53e55b06c3ee35468be6ab29b3db7fd063e"
            "61cc76bcf08972be36cc553e03cba6bdf40fcb3e23739d3da77a5dbe31824cbeca6da63ec8d8123d51490fbe6b3e4a3d5ba568be0ea882bc"
            "b1830c3dc2e9dbbdaca2923d109d363e436649be80440bbd4421283d7ae3fa3c6df7173e45cb16be0cff593edb87413e1ff553bd1d27863e"
            "79b7993e2dca9ebe55520fbec0da243e154e193eb2573bbee7316e3e45e5dc3b25c40d3ee904f43d2420093d4935943efefcb43dfa27fcbc"
            "7396083d408ea53e789165be363ea13db92116bfa8f22bbd41f7db3e0665213e8ed3403ce5b7ecbbeb45abbeb0a9cf3dc441553eface3dbe"
            "7935d9bef25aa1be60923abee30c89bff5aa863dd428f0bef7cdc5be98dbe8bd94aebb3ed480a13ebe3e9fbef1d3e2bde707e0be1eac5a3e"
            "bd38e03decf6d63ee316fbbeddc7aabe24e6e4bcaa5bbfbef266273e16821d3e8d25513eb764fb3d3ee657bef120cb3d16bd043e6483c5bc"
            "82fd25be6d8b9c3d28b0dbbe91302dbbfea64dbd98171c3d8a43abbe97234a3efab0f2bdd04b45be9974013ed86539bd050da1be499b23bd"
            "63f5183ed68f70bd5ef2303e8d648abd42259a3a136a0d3da2bf32bd66e9a23e7ac8dbbcb076403ef34b0bbe29e1803dab5c27bf1502f33e"
            "4733263e9ad40dbe29db123e9c38acbdad1a033fb6069fbb8ad71fbea597d63e66c5de3e5b61203ff6bcbbbe0876363eef24ce3dbad791be"
            "f40b36bf8c9ec4be6413b13e0c64663e0ef4573f5f2ea23e43c2ca3eb25a9b3e0a9b50bedadd5abdb1bf3f3fb5cad2bda2d3023d1642e3bf"
            "5dd4d6bd02d41f3f3a26013e25f6b5bba41543be189d8b3da3d95d3bf65190bbdcdcfdbded4286bd7b33113db5ff333e3d386a3ebf3df7bd"
            "bc16803daa1ddd3e13c4173e45073bbef53f373e8183623d9abc8dbefd74a5bedfa6173e4b8c9b3df91b323e6a8727be7a112abdefd794be"
            "95a81a3e62e5b33d82d37ebe00ee8a3e7fcdd9bcce8946bd4652af3e56be72be8b49093fcc7a16bf5b9236be52f1b43eb24b69be519bb33e"
            "75288d3d6513d23eca7a943e64f799be170c633ecafc0d3ec28e043e936b3fbe2be3dcbe5b45e43dc4a5253fdbfebebe01f33fbea11873bb"
            "8d3d0e3d20b9c6be9f69453e06d6af3dd49685be560e41bee13841beb602ecbeb09c29bfc4c8eebee81bb5bda3eabebee631733d5c4a663d"
            "2b3ec5be506021bc49703dbd746d84be8c69203ea577a23e6d49d63d3f4581be3da1ab3e949347be9d368e3ee6a3c6be4085e13ddba3403e"
            "40ec09bbefdcaebd7f2083be37d40fbe1b3b16be409e1d3d676c3a3dfe4b21bc27867cbe4f36c4bd7c38f2bd2708723e616392bed4f933be"
            "c6618f3ee99eabbca9021cbec25d86be791d863d81a8623cd60083bdc0f3e63df2d5d0bec91a6e3e891ad93b173e8b3c0236703ea26aa3be"
            "9e9da33c22a4aebe399ca23d04d1263e88d97cbe01a2df3bcea43f3ebd33f63e3c283abe00722bbdfc8ee3bc74c6d0bd84919bbd8244eabe"
            "beb7bbbd824fc73d663b8dbe699f0abe267974bc65899abea2edaa3d3ff339bd2362d03b6bd1f13b39eb1abea688a9be2ef788bc4b7c983d"
            "bd91093d12d215bf0e7f053c9be22a3e0a68fdbd2d6383be7917da3dafae153ea21763bef0530dbfa79fa5bd4448febd08a882be479e073e"
            "65bd04be659700be5f5aa23ce223f8bd5e278d3d86874c3dd48b513e4a0a933e51374f3d05d3813e84e7683d8667d33d27d34abd7cd51b3d"
            "10d72d3dd7efdabefc8187bdc23f263bf24ca3bed4a08d3d78b7b83c963c04bf122120be42887f3ced76243d5e38b4bd2f6a95bd26a1a63e"
            "eea4103eaec0a2bd882b2abe006a613e14ddc13ca30e503edaca123d0c121f3ea07fbf3cd1c2303dee302abed0d3ac3d404d953dd339c1be"
            "61f2833ef7bb743c1e61ddbd862d563ed18ebebef9a88f3eab4ff03ed8f832be2aa3f6bdac4a67be3c1cadbed9e54c3e7460663e09e1afbe"
            "84feb1bd50026f3e71312ebe3eb07d3eb71a223e078e6d3eb4dc633ef966113fc96b3d3c7c965f3e2cf9853e59867cbc5d6d80bcd32a52be"
            "51661dbe73ba2d3ed33dd33d3ae7133d66f1cebdf15b82bc7132ccbd7e359ebde5b6b9bd716ecfbd54a5d53d1940bbbd83ca09bda989c83d"
            "26d77bbb7878313e46a2b6ba2f4860bea1620f3e57030f3eb576bbbd099043bd242c793efee60e3c156d62bd63a34bbd09402bbe8a692b3d"
            "ea4d923d7768d43db4a1d5bdf032543e6b9606bd6583d3bce0431e3e6ed2d1beb1441d3e934f3fbe758ed93d6dfade3d08173dbeb921063e"
            "5390783edf9e473dde24563c96acf9bd2466ffbcb593c7bd244c3bbdafe6a3be485217be746e9ebd88ea273ed1b0e53dacaca6bcbbacc2bd"
            "5f70c9becaf3ffbe8b9055bb4b493d3e5b3f8cbe2707dfbd8e139b3d64257d3de5c328bd79de66be8fc7c4be036d863e825ac6be2ee4453e"
            "7078493ea1ce3abe7ee5ddbd07062dbe9bbe69bf4052ad3e074b96bd881aa13d749125be935c5fbe22feec3e86a0bb3e5dfab63aef110dbe"
            "3a5004be0012ad3eea4f29bdad8cc63e35d0563eafe7c3bd9ad8d2bd66a2fbbe921c1ebdd101733df69517be5cb332be8254ae3e4dfcfd3b"
            "7b9a52be861899bea5b272be417e0a3e68f97a3e3abc7ebe94122dbef02b393e501287bedf90acbd1ea639be8748d8bebee4a5be18a1a1bd"
            "4b8143be274e26bdffbc3bbeb28a24be0e3af0bde7285abfd4177f3caef131becc9c253f1f3ea13e702e2fbe7094fb3b0029223f2d1021be"
            "eb5279bb0c6905bedf4f0cbeb3cd4e3f1f0df53c543a38be8669813d365724bf104803bb624bc93dad673c3c8096acbef6902a3cee555fbd"
            "f269ad3e05c277befae45dbe615d553ea585dc3d9f637ebea0e5d63d99bd6f3e4436a9be4f4dcfbeb2b50fbe91764a3e52c7813e041d833e"
            "c75451be192e35be14090f3ecb8ee33e88ac613e4285e63ef546723e5e8b863eac94b2bd718b21bea96f16bece28eb3e45c53f3d2040933d"
            "74c9c8bdd2825e3e2299b3be4281673e0c5dd9bd1305ebbdd0fb223e10e92dbeb61c1bbe0b9c0ebe3462c9ba2b53c5be50d7a13ea635813e"
            "15748b3ef2053ebd5a6c223ec3451d3e8b5ad7bc064cc43dd5f41fbc746fe9bd9041803e9d82a2be381b563ea35201bc556f113d80bc0abd"
            "fd663bbdf9f922bf385f8a3d56c38b3d3dc81d3ad30e5bbfb6195bbdb0e10dbe12c140be542ee1bcde1d5fbda116133e42157ebee7c12abe"
            "5649bf3ccfb9283e0f3b9abead795f3ec1776abe516853bed544abbddd376abd4a34c53df2b0c6bdd34adb3a6833a3bcf7611bbe025cca3d"
            "c62193bdfd6ab7bd69e4a9bdb0863f3e2dc20f3d799b03bfaa82b5be4e46e43df8080d3ec95633be5eb9c0bdbcfa0a3dab3ab9bd55749e3e"
            "2358803d696eb53d61de5dbd96bf9bbd309fa63b6c70923ec4bc1a3e09aaa13e966766bebdd6f23e2f25d13dc33ac8bebd8697bef4d1aebd"
            "ba606cbe81b8953e4620013febb37b3e92fc98bed56128bfba3781bd1a6a06be495d14bda477343db9fd593ee6a1153dae931ebe1a4b86be"
            "1c96273db2d4f0bc35187f3dbdce94be8031163e025803becacfffbdc1dfb1bef712233dc6660c3c51c9a5bba2a72bbedf5242bdbe69dabb"
            "95ef90bd443912bd952965bd543d7abcdf74033ee05d16be382f993c64a38c3c8db61e3cd3a3b83c4c24df3dda354d3d838b82bc493a9d3d"
            "ec2215be2121863c760cd4bd7cb14c3eb5a8afbd32920e3ee86b0fbef31b9cbd437c3d3deff60a3e193b06be29c5a8bef373c4bdbce7123c"
            "d236dfbd976fa3bd99c7e73a85ee9abd4cce403e64de93bdcc5aeebd14e6453d0297c5bddf35963dccbb0b3e4c16e0bd40e2073de9f0663c"
            "b2dc26bd2d919d3ea15e7a3d372e02be7b16523ecea1f0bdcf5e83bebc062e3e9f0489bd78b42d3dd954363dbccaacbd590a343d00aa6cbd"
            "a35091bc222c9fbe738b80bd1beeef3df286123d94861fbee03453bea571d33ce05d5b3d2d925abe5e4801bef32f43bcadd99aba70e001bd"
            "ebec84bdf94a163d2653c23e4bbaa53e0fcfff3dfd059f3e602876bb591a6e3e25aea6be48db20be19edeebc927394be4ca67d3db12008be"
            "7bc16f3ea86b26be9d56a7bd122b683dbb6821bc1210d53daf1409bd4de30c3eb25e3dbd75542c3d758025be08fe923d4a45a8bbb68e3ebe"
            "80ddd43de5315ebd967d013ec93789be9074a2beac8ce8bd42437bbe284a153ee9c3a83d655db73ea001a23e92dc593e7919113e861d76be"
            "aa6470bf4f7952bea2f2c4bc927327bed474603eca94bcbedafd97bec08a31bed75c44be5be08cbd3134d23e5b5bc73b3573353d0ae3ce3e"
            "9fd77e3e26509bbe998eebbcd4cc87bdd7f188bede530c3ed34c80be051b643d7360e0bdb4e8b63ec099503eaf219d3e4ecd143c885149bf"
            "f6c015bd5523643ea344b03e3b5c7dbe7ff6453fc29ec33ee50892bee72e8fbd13557bbeb321103ebcbde43ed7b4da3ec9b1813d09fabfbe"
            "caa56c3d3f28843ef7a87abe6cb5f93c1f3303bec78a6c3e9f6d8cbd3b9f273b3db47fbe48f052be41e3203d9a665abdc331ee3ef7348cbc"
            "b72ac63e9df201be"
        ),
        "<f4",
    ).reshape((39, 32)),
    np.frombuffer(
        bytes.fromhex(
            "8d3708be8eb7443e2824723caa2a02be49399b3dd36136befd56a0bdfc84e2bc199539be49f31b3e1544be3d9b338fbc196c55bdf017463e"
            "bd14cbbdcea8f5bce57f1fbe37bc79beda531dbe93726b3e3b6392bd419a4ebd79c73dbc3b2f2e3e76056a3d85cfdfbac1ac4c3ec1e219bd"
            "2e7da23d4a6409bea78998bd8ac1a1bd"
        ),
        "<f4",
    ).reshape((32,)),
    np.frombuffer(
        bytes.fromhex(
            "ddd4c3be74a5813dbcfdd33df17c803e6cca2ebf28cf57be01e252bea2ea60be4a9e9cbea2378a3e4bbe363f96e2003df1a591be98e37d3e"
            "2df4f93c6c61c73dc21db93ec071aabe487b4b3e96cab1bef55747bd40ec233ef4a6d3be53f37ebe4ec094bd55fc353f2b6b293eb7a160be"
            "d8b0093e05c2693e15b8533de4414f3df6b5023dd44e413e78b79dbd79dbd5be0def913ed1ce27bdccbb14be285e8f3d7ee6ad3eed6e3ebe"
            "268f133e02bfa33d9355d5bd5e6fd8be2533b1bd193b9a3e0f481e3d3b43adbc497bf4bc9961133e214ddcbe1b5cc2bee50bde3e52bf4abe"
            "c3cbba3c07e3a03c6332bd3d7869563e289cb1bedbd0d1bdf044783e4b28a0bea820303ea2871ebd5ad36cbece55413e26790dbed1768c3e"
            "c03ee43e678180be2070cabe327546bd4b8791bd96f5a8bd232d2cbd875f86be859c0e3f95f909bebf8b8f3b447daa3df0c4173e448dae3e"
            "0207863d878802be41c8b53edbc1c33e8a2d80be3f0776be6a15233d645b763d8667ee3e47acbfbcb8ed4ebca5a9a7bea5702f3ea4423b3e"
            "24d6993edd4c88be2d8968bdc2a081befc33163fb0ca403e371c64be9c2c523e103eb9bd30cd963c9ece603eb0654ebbec41053e48dda33e"
            "30d3173cf29ccdbdd920a3be12c6243f835f2c3f08669d3d6906b9bd5459623eda9b753d2312003efab31fbe66bea0be99b237be53f4033e"
            "da825d3d5ce0053f5392b8be88463d3e062abc3ea89c1cbf1cf0af3d3e27bf3cc7047b3ee0f885be71c6463d419d74beda5224bfabc13cbe"
            "37abf4be3d5fcf3df43c673e7f163cbec9799bbde7ef1abe9227ba3d77e5063df790143e5f75313d4315f1be2429a23edf7548be36afe83e"
            "7e6d403e1d5e6fbf8938dcbd4911f4bedbf5c8be782b4cbf4dce82beca63bc3d0baced3e7119393e7efc82bbad6a163fd0968dbe00a4253e"
            "c2c4103e1e170c3fda0d043e7f6a593d40e6963e07278cbdf9a817bd8f425b3e874cecbd4381793de7934fbd4a46f4beef2acdbed905b83d"
            "da6ca2bee35e14be0b20b03e43a6fabda79a12be6f88f73e2a447c3ca7a94b3e51c8b5bca648873daf20f03d2f43033e8fe5f3bc209fa43d"
            "cf89d9bea5bf4cbe4f95e0bdbeff0ebf627135bc9d6945bf58d957bd41f2c73cdc381abf2f24c7bc8e494b3fea1a153f5f866fbec7a00f3d"
            "df7de7be6f30babe5b00c3bed321a83de79b0abe329949be8339063efaa1b2bdd4d904bf0325123fc3b99dbd4e25de3c809deb3eaaeb5abf"
            "cda0e73e82ad0b3defe7133dc9383d3e791d02be1277123d3e96963d86d4dfbe98b34f3ef35ce3be470e81bd6fe5723ec3f9a9bdd8c270bf"
            "adcc30bfc8e239bcc7a2b1bcd6f8bebb9d9d0abefcdbf33d8806c8be8f695a3e010df43da701f8bdc85f3e3d670a853e30617fbeec338fbd"
            "7ac013be123d3d3e8a691b3eaf14ffbe74350dbecfb52e3b7a4a87beb444a0bd928a1cbe48ea94bebb113d3d03bd0bbef6ada83edb8588be"
            "5a25fcbc8b24943e79adc9be1324dc3e8625383f0214df3d03698fbed463a4bd1da317bc0e6ed43ed1fe5e3ee7f553be19b8b23af8181b3d"
            "86ba7c3d794173be59f589bec485b43ec1e0a8be86f446bd859bcd3e63dde8bc0c9c943c0a4f1abdc96f263d9a5adebdb5381ebe3589abbe"
            "39d1f63c1a466bbe0758ab3e35deb2be4386ed3e5c6a8b3de5b4d33e90ca803ec3a6633ec0dd6bbd48e99ebdc351e33ce956ac3dde1eda3d"
            "d5df54bef5af91bed961ddbdfbfd1fbd894dc23e19c2cc3ebf1aa8bd2f3702beb31d55beff24aa3d03189dbc185599bd27bebc3ef8102e3d"
            "fe74a2be0ee9f0be70b43b3eb9baa53e717922be27650dbe54770bbf7678d43eb74c0cbe5837bd3ee1a5ac3e70bc9a3e0324a83ef68b40be"
            "5a623f3e41fa153eb1ef52bee318d13c25f298bd1735d83d823abe3e8982c83daeadb7bc17ac0abf3e37a13d028a673e70830a3ffa599bbe"
            "becbcebecd35f43e16a7433e7916853c297f403e71b1a5be04445d3e47392abe9055c0bd2fd513be57f7443e1723acbe91f20a3e633e6ebd"
            "f15d9cbd68b9173c6702f8bdccd84abea24f883e9730a0be9b3b74be32c616be5914033e9b2998be79f2023e9b4715bd3d32d2bdd585da3c"
            "1afd833edd7578bc001722bd3a070bbea863d5bd91e069bc7cfbfcbe66b6fb3d8d91213e9e0db93d80fc2637bba88a3eaeb7f6bdd03e473e"
            "3822093e6c84c63eae86943e1c0d6ebed9ef67be1e80223eae7bc5beefc02fbe5c413f3d13e3bf3e62804fbd8df1cc3e82f6aa3e80cd953e"
            "227a79bef4d5113ead4183be05fa0c3eefed813dbba4d03e91a9adbd3112253e7518353e6138883d71522c3ed55f2e3ec2b902beada9bebe"
            "d8b7833e969e2abe8ff3163d3cd31fbeb973b33dcbeb99be0e87af3ec4e01d3daf3661bea111a6be23933ebd7c543dbeb18583bcbffeac3d"
            "b24ec43d4d6ca63e169f3abe2b460a3e580c023cebb2e3be527639bef4f6c6bebc43a7bd7b6975bed5b6ba3ee707e83c6df5273d34c89b3e"
            "48721fbe6d3f8fbd6fa7483e9926febd2373003d3d3c25be3c804cbe44d469bdb9fc673ed046853b649fb83e056bc6bede9921bdef8879bd"
            "e6f3e2bd67ad493de481d33c6c2894be7da60a3e4b509bbe37af17be1d2d91bd42c7603efb0205be0d2d25bfbab3193e2ba28d3d8bf4fabd"
            "0acbaf3e9353e13dd671203ea7d89b3e70b0bebe7b5683bed474663d2fdc423ebcbb3dbe97508d3c049995bd83532d3c67020cbfa948a53d"
            "b101013f6aa38f3dd3818abe3e67e13a3d3d123ff6e33c3ef036d43dc62f98bd175aa5bb4ab99bbea7c5333b0027443f1efd953db8941a3e"
            "5dad1a3e2543c23e7f9eddbd7b5b4ebd2620a43eac9ec2bd2e2209bec0a200be5b75bb3e3c86313e895e0dbe27f58d3e351a7bbe06dc63be"
            "7834603e56f39138d233123ea55d333e0d7253bd7666403ddb000ebdc386e43c77d930bf4c168e3e95ad753e9cb9913d16090dbf6f5ac63e"
            "55bd8cbe63bdb83e6e31333f9877c63c8b9bafbdf34798bcfe3a453d65dd2d3d3f1593be5fffffbc91fa97bd6ca2cd3cd5ac9e3e2d38913e"
            "48c039bd830227be756707bda161a63e8d888e3ea9bb3dbefea180bd155b44bde97916bf342fa73d32ee40be8e7e433ef6da783e99cb543e"
            "4efe92be3fbd56beb099cfbd744fb53e4e7f213eb697783c8d0f19bd3c7a053b8cb9433e8c15e9bd5975c5be14e816be011d043d95b3a8be"
            "fd9884be446f5c3dea8367be1b27f4be2c63d1beb55ae5bda5739e3e5796b23b31fcf1bd12fb05be4b08123eba6a8cbe3d5b0d3e11496f3d"
            "52d409bd4264ac3d972c85beb272fe3d87225c3d54ffc6be301387bece989ebd314bc13de608873d50bbf93c1bb00bbe6d12de3dc9673bbe"
            "6045da3ef79123bea4cdf93d3b2258bb7688dabe79aaf8bd276adbbe08bdd63cb1a3e6bed75156bd591634bfdac0793e2edb023ef26544bf"
            "e825f1bd5ff92dbf8de0a2be965b9a3d3f13f8be401a2fbedf0302bdfc14a33e2bb3383dc0051bbff5ff8abe89c61dbf2b1f1ebf23868cbe"
            "17f2803c5cc3e9be4aa236bf3da4bfbe0b3c6fbd455791bfcbf99ebe8fe2143da24688be5b3b73bebd55413d3c12bbbd30db8b3e6178a73e"
            "125d5f3c54960dbe90e73cbdc74f103d8e30c53e77b2fc3dc340d6bd0ebf853d332c983d3a029ebe20c88abe9a77f23ddf559e3da2d3913e"
            "35a864bc33afe8be481d03bd3ce474be61be07be6de5453dc96d813dd6c5303e600ee13d377b103f8df8d4bd21068cbd9a3fed3e550f2fbb"
            "a32bc63ee04d623efce5923e747c263e980119bd1ea918be2d43ae3e39e9593de0a30f3d697fdd3d0383853ed85cda3d5ba027becacd8f3e"
            "bf630b3dae60bb3ea8de5cbd7d6ce93e931e68bed534ebbdc3233b3e2141a9bef81416be839bb1bd011eeb3d20245cbea33ad7be5e77193f"
            "82a9c6bdc7a0f5bb3b0c8cbc143111bf0642f63d008af43b434dcdbd956637be7af4adbedb79ffbd8dee1d3edc87b6be2315a3bed7ba0fbf"
            "3e53c8bda9aba1bcfce213bff38b89bfd10767be069e7e3a3aac9abd0bdac1beb9c01ebf0d1140be683ea4beae0e003e9155713c11f51fbf"
            "898e973cb3abe6bdb71e58be79bb313dc53ae2bdebd38ebd1973b43dee6b11bfe47a983e7d1e1fbea2723d3caf642bbe7e750a3f172320bf"
            "7d0d56bcfb9628bda21b9bbeb291e33d20be51be71ff6d3d7ea7d2be2b1a6b3ec68388be6ddf743d7a20e1bee5a6f6bd09452b3eacb2733d"
            "052a63bd557d453edd18c9be8c989f3edf22d43e5b5333bed4cb87be8db9423b27a173bdf0ad34bd5e8923be6948dfbc737dfd3e2e74e1bc"
            "cb5ff7bdadea8cbd0f85cdbd1d8654bd7e29003e82898e3e5a774dbef6b1b23cf7639fbe1491893ca31c5fbded8c88beb9f9443e112e34be"
            "132296be4018ce3c8ae2473dbf2c7f3ef09ba03d28faa7bd41c3df3e8c8a953d076410be2715c53d6bf679be9cd31a3eeb6b9bbe9f503d3c"
            "619fc83e427aec3e508caebd5b3de33da17c1c3ea5f7c53da782d8bd04e648bec55f393e159d98be28ec9bbec295e8bed41d8b3b5af7ee3e"
            "65f16c3cb47b05bffdb75dbf9349febd2e7aa6beeb4e00bfe9710fbe4e6c79bed9c90e3d50075a3e826033bea042153def3f2b3e49f8e63e"
            "2bc71bbdee7a1f3e1f23f93df409353d7f8e0b3f860d6cbe1847f9bc9237823e894bd5bdc04b70be7945db3ca22292be35cb133e42a497be"
            "0a2e21be833d82be8b88a0bceed11c3e69b7e9bd29405e3cad90a93e917b04be85e483be5bce6e3d56687cbd2a6cf83e9c34dd3d7c835ebd"
            "db5d71bde703803d26ca6cbcf19e123d401081bea34aaebd85a24cbd21c9dfbd03ad9b3ebd8823beba58e8bea2cd373d2e37883e3c78503e"
            "7a7ea2be423e7f3db6af28bdac98f7bec255afbc4a961f3e6c71a53e18c29fbd95a3abbdb0eb3fbc0372b13e16a3e7bd383da53eeebc513d"
            "4d0d10be06a341bee08eb83d83bc593d176730bf9993e2bdbbafbb3dde5b863ec992723e098b9c3e4a7d26be6e9006bd5554ff3dd45c0e3d"
            "0e49173f858bb5bed97ec9bd9d6a523ea0bb2fbf1af3d63d5319e8be74d84bbd5171413f69e6fabd32b7e23c046cc8bc4235c2bea1de2ebe"
            "88be33bf7b84193df57101bed84d4dbe59b90abf96d48c3d16810cbfc187363e2259113fe7a155bef567d5bd4aedc63c77f36f3efcbd593e"
            "84ef9fbe61248fbeee1b803e973917bfafddd13d5d092b3c8cb5163d056db6bc7ad5f13e04306b3ed6d5323e641fccbdbaf4b13dbfd1803e"
            "aaa2b7be6888c8bde49906bc797224be52e4273f6d666d3ce574b63e468ab5bd53b6bcbc9fd4f23d37d1abbdbe47c53d5feeca3d0f75aabc"
            "e6a284bae7506cbe1fa4c83e73239b3e37b7b53d2e9ad6bc86db2f3da8a12cbeb85f003fc4ea87bc6421e6be11647f3d2cf4ae3d35a9943e"
            "67281dbee6899abec05b38bef36cbbbdcfc283be7c24eabd3487acbe4847e23de5b15ebd961b05bec5333c3ed8a8613ef8ea27bfbd32a4bc"
            "ccaddfbd6fa8d2bec32866bd11ec73bea7c3a33d476818bf864dac3e374e96beddac55bec036c13e61516bbd16c920bd373e35beac0728be"
            "0dd0373c3699ab3eeac2f1bdd060ad3d16e302bfff79f1be491169bd199212bfaf39243eb92604bcd827acbe78779dbe2b9d4cbe7bafa0bd"
            "af4546bec1dff0bef9d0a4bcc41d46bf30b3eabe067e773e01cdb8be81bb803c17e8ca3d5e2ec13ea386bebe17ea993d6c2d53bd45b1973e"
            "2ba9d5bb675734bf19b792beaf899d3dfd4d87be8a869e3e1b3a6c3ef67c363e24f98a3de3e0a13c71e912be3f1fffbc0984393e3414b53b"
            "a1ed5e3ecaac4fbe95624a3dd5e978bdc670f4bbab8a55bc34628e3e3dcd183e3f980a3ebecc033f40b248bee1d667bee5d5833dd26d413f"
            "2a18063fc78d733b29dc93bea681e53e965d093e0f5b01bde40ac33d32cca1be1bad893ee325b93dd723023d5dc4853e18b0a33d80088c3d"
            "5297b1bb53ce693e0915d53de607b93e52faaabe05cc1cbef569913cfade103d0ec4553ef00191be6cfd97be9c98053f48c2073fabbd32bd"
            "187b60beed8a963bd483383e0553073d6ba69e3e3e97cc3e5cbf3abe045c0dbe938d78be07f8e43d33d2313e10e8d0bc089a02bfd2de8cbd"
            "b63898beffb9823eff26153ecb9a6dbd390a2abe1ac4f0beea1eacbe0131ebbe6dab85bd813813bec0fca9bc4fbe0cbe21a5393bc968dfbe"
            "b0ea3fbe20a67a3eba5790bd9d83ccbec9becfbe39ee0b3e050922bfadb018bd5117a8bcf8623ebfa4b5cabe5d7fd7bdd0ee08bf5275eabd"
            "ad01d3bc4040b5bd8220003f101010be5b78053e5122e13e7e4ddfbdff17b43d34b8d73e1e74913eb7c681beda69e93e61f0443e8a7a4abe"
            "fab6813e7198acbe6a73ac3df82e613eb68c103e9255e2be9a2bbebef1537e3e7e11ef3dfd35d83c8801933e8f34453e44300a3db52cf23e"
            "43b40bbef7dc60bee2648e3eeb87973d93a2573eb0f121bf03e0873e54a0163fee5223be2656e8bdb420fa3d7fcdefbdf3446b3e210da7bb"
            "79e910be783b5dbd46da483e13949e3e27ea2cbf59606a3e7c72303e49e26fbe9cd49c3dc058c3bd6f81bb3d713da1bc9373a3be6f97d8be"
            "92ba0ebee2ba44bee93e35bcff9c163e6285413b69b1c93d1186763e9e04d6bd7935e9bd970097bda866a33e6fc0393eded7353e2728a23e"
            "4cfd95ba2f22a0be5d61973e343435be955fef3c43df1f3ffb05c93dbc35cb3c8e4e81bee41ed5be9d33c73e1e170cbf1e91e9bd6ee0a23e"
            "1bfba23de139c03c7d91b5bd62524cbedcee503e35a8efbd9feb9f3e1a7e32bd40c7e93e0707f0bd8e67aa3d198b843eba876d3eb948793e"
            "90d6b23e2b1a08be83e27bbdb8a4debd5740ae3e7ef818bf5bbf02bfee20afbdd22ac23bc88d3d3dd38d863e16f56bbdce6f6d3e43c977bb"
            "0bd65ebd506c9c3d944c853ce0ae0f3eeccfb13e3748243ebb4ed93d1124a53ed9bbbf3d709733be7d12883e9a75473e09f8fabd05b02c3e"
            "e2a5f6bd19380bbe8e88d8be16228f3d723163beed3ee23e945860bd42dc093f2249f8bd1c26203e3292573d8f945c3e60358d3eca2c093e"
            "20631e3fafbb41bd01179bbe581ca9be2bfab23ebf41153b6eb4273ff05275bcb77af83d8b284e3ea48abf3e7708f63dc85a853d6b94823e"
            "cc52353f68ac76bdb6d68a3e2bf058bec0fa4cbcba1b2e3d12944dbf9d9c9c3dde11d5be80682ebf3600453fc24c33bfead94fbe656e0ebd"
            "cd26d5bee6ec7cbe585303bdf0831c3d85e32dbf9cc9c83c0986d8bd116abe3eb74610bd032a083f2a1025bea84537bd4e0a3ebe881275be"
            "3ef3783cf8c892be651cb4be277512bf7676a5be5aeca7be955bb7bef4551fbe3f02a1be7678ab3d589cc1be682d8fbe629e85bd1f07c93e"
            "e87eeabde70e4dbee9617d3e9f4405bdd224cfbd209380bc72ed293f6b28e6bb09d9b43e56f1a0be2bf6d9be92a8dd3b0956f23bb2e304bd"
            "64cec6be85b5e53c271d413e2e623c3ef3d2113cd776e03d388ed8bea1e9793eba42893eafcb573df282893d4a59393ed0af393e7181d13d"
            "cf93483e7239aebcf7c4403e00d6873c5f078cbe80808dbecc46adbcff1742be38c7693d4a24f13c165fda3dc3f89dbea2d4603d1aac8ebd"
            "ea965abdee22a13d3b0983bdbeb91e3e47072f3de79233be73bdd8bd36d6ddbe35aee8ba7f2c65beaa01b4bc7055033e20294cbea4ecb83e"
            "7774a9becb77693e9eab083e08a633bd229aaa3c6b25103d0c4104bd06de073e9dd1a1be548f1cbd1065e4be89040cbfa81ae1bde94df8be"
            "9ead1fbeb14022bd5ccdd3bde9cf2ebf0fa495be2847d1bbed9360bea37006be99c2bbbc1d3dbdbe1c016dbe5bc459bda2adfcbd27c7dbbe"
            "ecbd033dcf1d28bef5a8aabeb1a90d3e66eaa43d40c72dbcda2427bbd3dcd0bebcdf193d1c971d3ed8baa93d7e9f643d3d07953e91a8f83d"
            "cd7f103e883331bdd1e54bbd079924bef2d55a3eba92423e7f05593dc383403ef606e33d7ab099be30f6f43d643b003ef019aa3b7516e93d"
            "d135963e8065e03e2f548cbdc4840f3ea6b53dbe38fb8c3e9518c53e1c59cc3de13c85be8a1e7cbde28eae3dcdbf5dbe163fdf3d3d7a22bb"
            "d0361e3e4173c7be49f4843e6cf883be98084ebc265386be312c3c3edba160beeeb7133d7ed9f53d292cb0bdbd95053d3c1583bea75c44be"
            "35342e3ec291933de8150cbefc89a33e0a8da33dda1f25bd419f77beeae993bd55629e3dfc93bfbd62af533cf264acbe976bf53dcf773bbe"
            "f3c034bddd7a133cbb55c7bd0747f43c004b763e4620ba3dff2ef9bef594053e601be93c2ca30b3d4d14a7bd3aa2793de98d42be9720563d"
            "9ab10dbce274e93d3c231ebed58c5dbda022f7becb1dd2be59caa9be15e9f23df1d6b7bd1c2e3abeb83258bee66918be0250ad3cdb7bb83e"
            "667e4ebd35aa2f3e173907bdb44eb23e29c1b43eabf9a53d940fee3d3dde233e37bcf5bdc9bfbbbe0358923dd4fcf53aec807d3e9e411cbe"
            "c128bfbd83fe5bbea9419ebc68ecd1bd75912fbe5492703e1b3e01bdc508f1bdf52b79be0566d83e87ed2c3cdc88873d08e030bede9f13bf"
            "1ea53bbe26e99b3d5b1fb53b374c12be1f86f7bd246f14be7d97943c8756a0becd79603dc207bdbe36970b3fca20393e13ac6abe4b1be5be"
            "b01a00bf4628323e8a7f18be5c95023db62b85be18e0ed3c1fee333eac2be93b4f5d1fbd47671f3ee30708bf4009a8beecd3723eba46ea3c"
            "c6a5103e796041bdf60986be7d96b6bdb3a5a0bd75bd7c3de7a693bd9eb6c8bd32467d3e7c9fa53cb4f3e1bdb0abae3de34a79be186d0cbe"
            "a83759be3ac3b63dc850f13d621dab3c33f4a23e0df0233e4074bfbd52a7953eda6bfa3c0098d53ec88e09bdaceb9d3e9eeb5b3ed2e1203e"
            "e728d73df06f06bef8442abe4ee7c5bd57ffee3e588da53d64e4e33e14f960be691606be86f2433e9d455e3ec375043eb295383e6778aebc"
            "c6fa423ef8aaa8bea1012c3e0877fc3d4de74f3d5fff693bfcb378be66d40cbe46e5853da974773e0be4513ef2d008be16ae3fbd6a8f4ebe"
            "5b03973e735ed43d57f5ac3e9d1363be26f561be19a802bebc52263e065a2e3ebbbe953ee043263eb193583e001c303d99a6443de860f6bb"
            "9a66acbe054cd63e76b18cba559d7d3dd7a91e3e1b1bb53ebc26abbefd0420bec083d83b50dca7bcf32e2ebe5d0bd53dc2c4abbeeecdebbd"
            "3c46c9bdcdd3d9be59e77dbe35133dbe3dca0bbd7b61713e61cec9bbd7a9a93d8384b7be29fe223e2a540f3de52a363d5cfb94bd35274abd"
            "58e2c8be7e7e703ef39e5ebe4653adbe505db1be7a88663d28e54ebe28413fbee13d31bc50dc343e0b5cd8bd0612bfbede6cb3bec219a2ba"
            "bf7328bc328e1fbd94db953ef5ff80be17d87dbee4e728bfb20ecb3ded37fbbea2a58f3c9fe28c3e8eb1c9badc31ccbebb25893d83b5d93d"
            "cdc775be999fdcbdf035553d831522bef9f65bbeb070fd3d66b6d9bd118785be03f0ecbd18efeebd18c507bc704d4a3e48aa153db9e9c33d"
            "83dead3d4d1899beb5f659be719cb53e310dc9bdbb1dbf3c5a2b133e977a8dbcfb928c3e1f2fa5becd0b60bebc074ebdb001093d44a5c83d"
            "6d2661bdb778273cf227093e5e2a67be87fd04bea3df8b3e36b55f3e8a6b4dbb07c9873eb548b23ddd1eae3e7fe9213e80efa9be6becb6bb"
            "11f5e0bdba0048bdbc6f773e06c5553e97158ebd6025dabe51879dbe51bdb03e1e9107be56beebbd4b28cbbe4f104cbf7f2b493e6d5201bf"
            "9429bdbd3ed52ebf56d6ebbd2fa18dbe290de0beefa33e3e3076b83e42ce563e88ead1beebcdff3ee8f119bfc63923be5b84bdbdb47d04bf"
            "cccee4bd98e4e3bc17233cbe482c63bdf7e7e9beb0b021b820197abe8b7fa93d972b9f3e9cf79d3d79bbc93ebef7393e73a88fbc560124bc"
            "6f377fbeeba0983ed1a197be685dd1be601e6e3ecc9c3ebeebb048be59a0353e0d9656befb7936bd5f0c00bff31f14be4639a23d78aab23e"
            "7a10c3bea800573eaf3cd7be2086733e102c9fbd30c95fbf86007a3daaa99f3d914d7d3e40ac433ebfb51cbb664479bbd851ef3dbff323bf"
            "27fbf93ce8b7b8bdf1b2c43d605da3befed83c3ee5d801bf125cd33e615407be29a26c3e03a2b4bee84258be489376be697705bfdeeed13e"
            "f81ddf3e66189e3deb868abed5b862bd7238b13d69a9d53dc5e1b73e986a0bbf771314bee9ca9bbd00cfcf3bec5d27be38847b3ba9c109be"
            "a5cbd5bdef8726beda2656bca604a6be79f97d3e285e81bd23ea373e35c0eebe307b80bedb21853e22f5f33ed1964f3fa424823e0473163f"
            "4533933e01a03a3e8ac6a73e7230e33caaf2a53e8aac943d7fbc60bd2ecef1be802eb0bef1aa403fc32f8d3e625f91be592ec53e824b2f3f"
            "dc90833e0364963ce16d89bd780a24be82710b3efaf7adbeb8c315bddb0b003f1d8aea3e63b29d3e074002beac0e7ebe3150033d52d82e3f"
            "653dff3e81461a3f45f271be8df0cf3ee34b2ebfc7c563bed3c5033fe29ae23ea1b7d6bed5e53a3ca826863ec815cf3eab06833e4f60143f"
            "62bb2e3fcedd43bd7e68673d76df2e3f4e473dbe3e44debd1e10f43e5a55cabc4089883e062ea5be5d58d53daeb21d3fcc28f13d96d5f1bd"
            "5052f3bde1f94bbe9762c9bee063613ec9fd00bf24bde53ee6a6d43e186bc03e9ea88ebb0e807a3e8a29603eeeb32fbebfae963dfed23bbe"
            "96768e3dc678903e6c60a03da3982dbeb3879dbd988e9ebe3f25cfbe0bd7f8be5dd8a6bd98583c3e57469e3b4df253bde2dd0abe1479a1bd"
            "b717d1bd9002253e79d6343ee9b8823caa5d38be118654be20d924bc6b3b0f3f2a147cbde40b103e3e58a33deb0818beb3b10f3e2d6371be"
            "af44cc3e3f2f24bdf2760f3f770d59be8e92103e21c496beaf657dbefe26963d2955e1bd420cbebeee31ba3a088a4f3cf659e23e9fa1e43d"
            "229a473e8202bbbca779aebd5b93b1be5517923e1f769f3e0f7496bdc02954be90ea05bffb5548bf10587cbc513e1dbf28671ebfd10950bd"
            "720b39bf6a31f73b102035bfdf5e8b3e740bd83e0ad612be557f33beba9d103ec5e40ebef46e0e3eb4aab73d000d33be45d360be8af217be"
            "8aee26bf393909beefc47cbe594ca1beea236bbf943c73be80442bbd3ce3e6bef287ebbed6ee04bc881e8d3e6cac35bd29ad183a431a513e"
            "95387bbdde48853e024b8dbec645663e1d83f13d40b9a73d6e242d3d9183173d0180ad3d079b75bc5b2213bd1ec70fbe1dea783eafba0dbe"
            "d9ec74be97188b3bb4a8c6bd45e3ec3ea9c168be4eba5fbe7ccc313db702363e39accc3ef421f5bd3a9749bc022f883cc983343dc9815d3d"
            "b58a883e6e149ebe758e87be9916783e56c6613e306c013bcbece33d93c8823cc1ae10be025f13beed612ebd5c297b3d40e9bdbd2149843e"
            "4cc583be43c45e3efc462a3e679d723ed15404bfc54e223d94b2913b40dd2bbe713f0abea2aa9dbe1f1bd5bd655ce9be135d263d4400fbbe"
            "396068bebd950b3ecd1f64bf4c2a37be94ddbe3c0c748b3dfe6ee8bdcd72a0bdeb871bbc2f64a53d0f2a86bd935487be29f8b6bda3d258bd"
            "b2a0bc3d4a009dbc39e2d0bd75af55be8698c53e6cbfda3d86ca173d763943bf36eb293e1e0728bf947eb0bd5c89803def4a45be61d82cbe"
            "0180183eb26cf23c00df17bfb42808be8f7ccf3efc8aee3e890e2fbe6dd4b3beaf5438be53a53bbd929e033f416922be246b83bc767d42b9"
            "9b5763bed68c24be587eb4be8f8de93c0013a23c0722bf3e5293ce3c14d3f63d7d89bebd5791e83df17e11bdce95503eebb3f23ce35440be"
            "b94024bd4f4ba83ed879303de2e28bbdbb798d3ed2b64c3da4d30dbe3a9960bdc781e1bdd10d823d8ce2c73c93885e3d77118ebeb8ddd2be"
            "ac6ed73e82c9d23d52459e3e39bee13e866b473c2cb64dbe428ef73dab79fa3ec411ae3c1f2f8ebe93e8bf3ea0fa1b3d82f4e63e39e6a1be"
            "fd992dbb984cc93e47311cbd7b58b93e1bc2ee3eba6807be01f79b3c2b32a53b45fe733e8218af3e98615bbd3661af3e34276fbcfd92d03d"
            "2301613d504eae3eee9fafbefc52c03dcf4f373ccb375dbfaf30aa3e8da352bf1b4efabb55d837be49c876be42ea503dadc61c3cadd06b3e"
            "ea88b5bedbdf0bbedc0c7bbe9cb8c93e871107be4b7ba6bee762febd8d7da1beb39665be69dc85be9cd6aabd2526b43db2fd6ebea006033d"
            "1e4c22bf391df3be40f3abbeae2a62bdecd121be373799be2806f83d8c0c44be8e2e8c3dbf7c4a3d58091d3e9f8ba03ede1737bdd5870cbe"
            "b3f56d3cf6c6283eda290dbc3158b8bc8503a73eea603d3e9d05a43e6cc09ebd750f48bd996ca9bcdea3523ecfea263cd56591bd7759fb3e"
            "d54b74bcd5c59c3d852187be267cb3bd07e6adbddf4d70bef8f3833ef2fc4c3eff92c1bca7a3a9bc55eb513e1e3efd3d6c356d3da0d1513d"
            "c929523e68eafe3ee234733edc06a53d0523583dd81ed63e1daeb93d5515fabe0000f23e838c35bd3b2c84bce4c241bdc4adcdbd3203d13e"
            "dda1b03c05221c3fd0a0e63d4966aa3eb561ae3e709cb33ea520893e0405963eccd5e23e2bf7fc3d9adfe8bd60e57dbcdfda41be67ebf63e"
            "85fea2be2ca7e23da06c5bbda0ad0ebf95d97abed615c0be844648bcd0c8d73d08e85dbe28440abe06922abf17c5933e3a14c6bdf2d0163b"
            "e72a62bd90216b3eea17953e1c3de0bdccfb65be33e09fbea6937c3e3de9a83e1d6d9dbea92e8abdd7c5df3d62855d3e52c7003dca84a5bd"
            "9c33a13eafa1cebe58dd61bde51a8a3ef9160dbecaf594be8a0870bb3e3c96be361058bdcece9c3d79568dbe4f37863d7858143e91f34dbe"
            "b612bb3d0abbadbe9710ba3d3daf1c3eb6c755be7726133ec43a04bd0ae925be023b03bf6e0185be9dca0dbe2095a13eb6093cbe2d08a3be"
            "8a4f6ebe91f0d53d288724389d12a13d975a893d81048dbe194a9d3d70e9403e53024d3d75cf26be614f583e37066e3d71f285bef20a733e"
            "d3af823e7f035dbec8b9613e901ced3df76871bdeb7e99be6c0440be167b913e90cf69bcdf91a03de2fd31bd5d222d3edc66cebc0eee0b3f"
            "a170e1bc82b443bfbf57203eea2940bbaa0013bed508b6bea1ef48bfd6f0b4be838a84be939e053ea147833efc9a033fbd0e3ebdee9c17be"
            "d300c93ee001173e3c4c303e330a9a3d959283bdd37fb9beaf89823da1c3b83cdb9782bda21c773e25cd6b3d87efdabea7babbbe6eac803d"
            "aab87f3ef0ec833e4e5c583effba913e95ae313e99a208bc00be0abeaae54c3ebe67553eca6d613df89febbd865c763e08029f3e1ec74bbe"
            "d6ff7b3c49bd06bdfe43e83dc8f1343e54376abe7cd69e3e6edf703e547ae5bda0ce4c3c282d95bea7a3b5bed6120abeeb36543ecf34bbbe"
            "dc61ca3cba729f3dd6c4ac3e3a754e3e48bb433d31a027bdded1363e7ad97d3e664c333dd906b83d5e0c22bd322a1abd6814b4bc6c48453d"
            "e63febbc8515d9be19ebbb3e5dcec5bd3a9617be70bccabe5fa3d23d5410883e458ebdbd1eaafdbe94e69abe1ef371beaf9da43e57c28abe"
            "8917623d93452ebef17461bebfa715be11c1fcbd1552043ece12c83e58a58fbc2e1137bedb6f20bdf222a23e7a9e20be1ddcafbef520a2be"
            "0c0c913e32d211be1a96d3beb6b3a3beef5fafbe3ec65dbd112984be41b1ea3e5a02013e1700803e887a1a3dd065aa3db0af54bc0576e03c"
            "b3ef5cbd1e63133d77b7f8be253212be89a577be78ea69bea9e7c13c7854b53edb818b3e92ff4bbfe0fdf5bed1edf2bd99a97b3d927d91be"
            "433fa83d0df590be6e9e1bbe65d509be3d54133e9bf8fbbd6b04dc3ea2f3293e483d253e4774f5bd974eb33e8616df3dbce79dbec8e128be"
            "a322383e5fba76bd05af9bbeccf5353d7e5674be00ccf4be4be1393e76b962be47f894bee20695bedba7853eaed74dbd8c40683c9959233e"
            "8429b03ed4e7573e66fec7be1b8db93c714a883e904efd3e7cdd573e7182b2bdf5c923be23308e3d297c7b3bcf2b693ebce8af3d9c6b27be"
            "f4af9fbe066a7c3d2c66263eb43fa0becccb3fbe5bdf853dc6e1e43d8b58aa3ee93e213ff7c4153f30288c3d419a923e522cac3ee25bcf3e"
            "dcfa473ea3b569bef23a303ff28f443ab1b7043f1b5c993dac40293ea8132a3ef8eef33e4c25ab3e0b8fbf3e03cb47be79c5f43d7a90a83e"
            "9e10323ed472fc3eacf8463ef9b8453fbf4c593b4b2682bd7959ec3e154c673d14f019bfe509b8be1254ccbec04529bf8238e53d834fcebe"
            "ffba30bf7674b73c61ae77be962fabbeaa46b4bea0e0883e755bb4bec91292be55c3e2be2596a03ec580d7bdeff018bd432a83bde30d22bf"
            "8939b9be04da1ebf873249be653979be981a933dbc3090bd50a343bfa5bbaabeb5b4d0bda5818b3d1dce83be29bd05bfb86c09bdec3e7ebe"
            "54d4583e0881973e5a1c73bdf754cc3e084d5cbe1984363e4fc6afbd048d3e3ea5837e3e625040bd0f53983da6d5523e735387bcee52813e"
            "99ca2b3e04209abe8e2b2fbe4a44e8bdfe5ef3be7e6bc93ef21984be78ed6cbeba6fa3beb857af3d5480633eff10023dc6a3973e5484023e"
            "9bfb8a3e034a983edde761be39838abe50af3bbe8225253e4a3bc2bdab02f93db6a3303e3b972fbd0ac44cbd4c49dbbd25321d3fe4ff6b3d"
            "1168d13edcc3663eb796503ec195d9bd3335553e4b490fbebc2a173e59308fbe3a29193ef85c003f10936e3e3c088dbc94431a3e2f8e7c3f"
            "8da6fc3ea2cbb2be52dcde3ef3de123eb15e88be7f41debd7910a63dad1bc23c93c52dbfb13703bebb337d3e8141ddbd3306733e66699f3e"
            "d20004bf277cb73d856b483fd5a122bde08a95be5b68cd3c0eab9a3e8e62e53ec5eeb5bd3693813f802a77be91ec0f3e2fde88bd20f896bd"
            "f4867abe2eebf63d82b020bf710379be4ec8a13c47acd2bd9fad253fc83a863eadf372be47d8a9be3d732cbe774cfebd018244be3c1d78bb"
            "d856eabde9bb8b3e4c40c03dc4d1af3cbbae1d3d9c0fd53d8321e53e6034e93d59e57f3d6eb09ebeaf8fc03d75d6353d61173cbd2a871b3e"
            "b60bb5bdbd791fbb4cb6fc3d4cf7c53d6b3209be86bd2bbea79dafbe4d55503ef1cc4b3eaf3652bd191c743e2d614d3d5bb469bea270523e"
            "b8a36c3c0f1bd2bd3f6df6bef2070a3e90ec143e0f18c73d5cd384bd99fe7bbe8725a13b7d4ebebeda58dcbdad6efb3d69a3343d99ea7dbe"
            "b14b97bedc6bd0bdfb2e303ecb638ebe5592a8bc8703c9befadabe3db2e0943ec31eff3e8478a9beffc198bdb2b70abe1db979bd8b795fbe"
            "8c5c493d3bbad5bc2c590cbf33247bbe5c4132bed87aadbd5dddd2bede1a91be4d10073f39c6f03dbb94b13ef524bfbebb2384bb711a153e"
            "d8b69e3e17db543c0086eab7fa55273ec5e4603f981f29be6986043f6ec97bbe3d1afdbcd18263bd7425293f2bf2483e1776b43d56c813bd"
            "8f1e07bf454b4bbe9d05273f017586be66d7b53e867145bde080b9be7fb5e63eb1a71dbe904b03be39e3343d200448bdc466053e07f617be"
            "5133d13d105f0d3d1ba7afba33c7743d54029b3eedf0e33d0171293d1c409ebd1cd2c7bde4b4853dd0a30f3e4f67853d8daf29be6205d4be"
            "479b1f3ea22cb73d1095873e76a8423d55785c3d8f1aa53e8055933e2f6e0dbe2e8c29bec614653e94bff6be95746b3d89fc103e744eb23d"
            "27f150becec9c6bd4b4228bf19be07be46b87ebec06421be049480be0ec385be7b36d03eb9380c3e41cc083e4ccfa6bd5ac559bee82185be"
            "f594333ebbe700bf1a90263b7610b8bee22831be8728893e9c0611be5b3cfdbdf4e2003df204e83ebd5595bdf95e38be535d8f3edeb0b43e"
            "1cd2bdbe63b28bbecee3a93d215ebabb46fa193dec9a8bbee1548ebd1ae853be5ab0b7bdd78d183e4c9525be2b6f603e52f6993fe39c043f"
            "2058f03ceda786bd02ac5c3e5829853d56a797be8a9f8f3efbbcd83e242d583e7fe1b7bd86707ebe417377bd352de93e9594afbee1e950bd"
            "e2f36ebef5faca3da77df23ee533f33dfbf6783ef21574bdbc2d86bddb31393e4ad5d8be2bd86a3df9b0d93dd0f2f23dd294803e9676b8be"
            "0f52d1bd6f33a7be54d0903ea034efbc3b8a7d3e0af365bdf36308be262393be3cc1483d93ddf73e6b4f113e7baf0e3eb5b7ce3e30d7203d"
            "ec990b3e8f5f9a3ee60ffebea95b29be2dda12bdd4bf76be0f5bf53e8c11c93d54c0edbef02cbebeac441b3ee9f6193e22e5ccbcb28590bd"
            "ecb5edbeec71b6bcd14f903d69ddf23ed837b8bd815e5d3e8d2aa3bd1661cebed73fbe3b0481293e31d3cebe1381803dc51edebde900ba3d"
            "a54f8d3d901e103f898c8c3e8965f03e587f453d46b1ae3ebd9e3abe1febe23d7aa1293e3a57c93ed47cbdbc910dac3ee1032a3ee439ee3d"
            "919b30bf0e62203e321ed9bad60fa63cb339a23e1151ce3e60ff893ece40773d75fbd3bd185d023f8e1e0dbf99916b3cda70bd3eb0ddf83e"
            "e981bdbc2f6c6bbebd9b8fbdc66e1dbe790bbf3e2e4d8e3d323e2e3f13ab2bbd4864f53d05d1143eaad120bdcda5193ec9c4c0bdcf25893d"
            "7f45263e920bcdbecc1ad53db39cdd3ef045cd3d5349b73c8193e13c55f1b1be28fd4dbd18f9d4bc1297753dfb34573ded23053d7f822c3e"
            "eaea5b3ec6d442be17c52e3e72468bbddf81b4be6ab61ebe95158cbd53379bbd1cb0143d1e7c34be0719473d21962ebe8a2cb6bd1da5d9be"
            "1c1e0fbe11c3ec3dc7756e3ed2020c3ea75a87bd717ca93e887855be7fe0843efb8df4bda4dba23cb41a983e3b8ef2be11ddc43e8368533f"
            "e530b93e518c613db7dca03e9dcad73e6e834a3e67faaebe5cbb113f6897e83d3dbcb63ed01b37bee9c196bdc184193f8227033efc0ffc3e"
            "36fdf73e7b3d9a3ebd6e933e7e5ab33edddcac3e667c753e1f5e583edfb7ea3e6d8a903e5a476ebdda27dd3ed7632a3fadcd053e63e0d8be"
            "1c46733e6c7581bf75ece03e253a7bbeee13c5bebc65803cab80253e7673d5bdd77afbbdb695de3e1bf0153e105bf83dd8e735beb8a6b23d"
            "8d9c75beb18b433d329776bea267e6bc68eb14bc387a21bf7d9cafbe52cd813d9478c83e541ac6beca9bfabeff607abd3fff8c3df14e523d"
            "77341d3e3851963eb3901a3e307d8dbd9a163b3ef709cabeb63ee93d9d07763dedaf8dbef510a53e37f5a53e5f0fe93ec6d8583d0bd55ebe"
            "193fb33def2ef73d0e7f3e3db1326c3e1faf733dfecf08bf17628fbeae4b29be0f2617bf8729dbbd853967be41c3c1bd4ccb9fbe6c2487be"
            "a93416be8cdeabbbc761f23e5f580a3e87525d3eb4dfe83e"
        ),
        "<f4",
    ).reshape((32, 96)),
    np.frombuffer(
        bytes.fromhex(
            "7841343d65ea053e349ac83d6a9e76be274dcebd1f7c77bde3bd35bdf826d1bc48951e3e34ce82be639617bf4447633eb90d22be3694afbd"
            "d5c8b8bd1bf3803eae1fecbb33d4723e888d243d0ed4c7bdfb5534be3ab095be2c1519bf2398f7bdb702543dd8554cbe128e05be4cb941bd"
            "dd3d933cc6c19cbe284d2bbd4b4d7ebe8bf1c73ca2e18cbde47afbbc2d8d273e8d2bacbdc4b245be271b26bef922233d8aca3abe95f4393e"
            "65d526bc1732cabd5eea263e5d2a07be7b2b12beda13a8beff714cbe0b7579be9d790abe4527843c396f813e0438eabcee1f2ebe4ffb08be"
            "d47cadbede3285bc546da6bd914288bd65cad9bc6cbc323ed050503cbff11abd08d8983e853e233dde4923be1d8e423b10d83c3c596fd93c"
            "dbdcc7bdf75a0abefdf645bb7060503d5ee000bc815dc0bda565cebbe0a5a03d537b89be1501bfbdbf8a57be4eb31f3fc08665bcfd7c303d"
            "c303fd3d62ca823ca598093d84361dbb7cbaa23ea35da1bd308705be1dc249bed43c653c99df993ded6544beed3d08be1bc316bebf445b3f"
            "a70357bc34bdf53dab466e3de729233e13d7a2bbeaccb13d90ecacbe0621babea5d1713ef9dc643e19bf0bbe7ecec1bd79889ebd01286c3e"
            "214005bf013e8bbec1f12b3e38521cbe6302debc220ede3a702ce33d2552df3d060181be734f143e88a19dbe4a3880bc6d43253e199519be"
            "01dd643df83b1cbf125ba93d648459bfdd5cbb3b85d2183ee2a1943f34114a3ec83e2abf447371bf7cd912be508a1dbf711fe93c2b4542be"
            "de61d7bdd624f1bea59e003f95ef5dbfc89497be1037f43c3ef0c8bcfb63bdbed2d23fbf71cf843ccbb5093e952091bef49cb23def8e013e"
            "1d6e373fddb426bddad836be10fdd93dbc5aa5be1ac377bf90e14abd1733003fa11f0dbef594f13dcfafe83d5be86dbe53aa3fbefe7b583e"
            "6a3cea3d8dcb6f3e312b6cbd830f653d20c73cbe5a6c64beda7d6ebe06f624be776f12beb472183e151baa3e110297bd40890bbe723b90bd"
            "ebb3923e1d013abeec6fe4bd58700cbe66252abe1196ae3ea831c73c1587d0bdea72b4bdf05bba3e0a221bbd67ac13bea041d33d6a9dddbe"
            "1c3baebd1fd8f7be9c8e37bb971c1a3e2e78a23e7daf42be1e701dbf1576303d2825aebed0d23abf7d7abd3d2d3a11bd6106fabe18fe393d"
            "0a54e3be6347d03d778f84bd8301a3be1b4fde3d2bbc343ef8e78d3c8e6d28bfc68bfdbe60b75f3dae8394beed2df0bddabdebbd5a90a63d"
            "b9ec73be753da7be5063ee3e67d9643e4cb49a3e6f5b373df26a1a3f8b31ff3e7dd29dbe5460853e168d11beebe8983cb0ec623e8d06f83e"
            "8af23ebe8792a5beff4a85bd0ff3e4be5b9bb23e23ab68bbec9ca13e537d8dbec1e54cbc43c1133ed53ed2be729fd3bc177a04bfa0e8333e"
            "01e4743edf21c6be54e6123e918ddf3e9ae8d43cfa589cbe9726313e607c1cbf2d52273e5eb90abfcd7b72beae0101be779a13be329be13d"
            "88f948bb4cd8e23d5f8a5d3c0159b03e156c193e41ab633dc809a1be84b6813efc0052bb5608efbe9e42c8be00087ebe3e1d7a3d0cdf07be"
            "7209853d6a787cbef96c67bdd0c64f3ee70230bd5ee1a43e51c0d9bd1a72123e567cb23efb8300be016b2c3ea0abd53d3b842cbe8c3d623e"
            "010f2e3e9f7b3cbc2063153eb301073e658a0bbfd9bb18becd6691bd7d11d6bd0b9cebbbd981203c84d1a4bdcc08abbdebb24a3e748f623b"
            "52819c3d868a72bee091db3d964a403e7fa27d3d4050e8bd5e0b4bbb28cf433ebf1642be9ad65bbce87d0d3eee1ff0bcd35218bebfb1ad3c"
            "d5eb093ea33b9d3e2973d9bcd455403dabac16bd08a5313e92df26bebd50be3da8d3283cfc5d5c3e5153a43c48a3e23ca0c81ebb0479643e"
            "9f51bc3ebe6b6a3e0bcf5e3e0b0f323e6b395dbd01b00d3dcf099ebce8939f3d0f8582beaccd73be44b4b23dadde013e44f2c43dfb646bbd"
            "c430a03dbd91f1bd113e62be163b3ebd3567873d1200d53e14bd36bdefeaeb3da9e7a0bd98c3123eed227bbd38804abc30f4073eae099fbd"
            "899ddabb0b9eb3beed13763e296832be14c8d53dd131c13e5fa7ea3bb4b024bebdb743be93fa443e1037ca3db7ff883b33a369be7908e03d"
            "a4abc83eb47b7a3de9e87e3ee86ba23e632a2e3d7a5515bd489abe3c92ab323ef23ce73daf45213e1d1af3bceeadb83cc2453f3e630a2b3e"
            "44bb193ed7dab2bdc5ba943e8224f2bd42de673e2a5596bdba1e793e2fe314be6c1487bda27a44be9137cabca0c3883db8cb64bc281c28bd"
            "95065f3e1af9753d0654433e1745f23d744fc13d156de93d9d3b88be0589073e4e5e6e3dc8541fbe53ccb33ef074503ea456e43bd68d6b3d"
            "6a1ce43ed9436e3e3a63aebdc9a449bec64f963e2a3e22be25e4a93ddf41e3bb217d3b3e9944ba3d89648b3efb826c3ea06b3a3eb06a0a3e"
            "417a513efee5393d73a81ebe85c0ef3def0a8e3e93a708be90271e3eefa349be277da23da264223ebfb49a3e55ff98bd5f7918be78df8ebe"
            "82464bbd7fa752beed77dc3d44b2403ed9f1273e4ed42cb91064efbc550a3b3e31a17a3c03a5e53d825dbc3df5f5e8bd5543d1bd426623be"
            "0086973e8334213c8fadb43edd088b3d07b7c33df14c97be1e0089bd2bd1eebd2ba3b6bdde2185beac8355bee01882b946b9b33dd506d43d"
            "1d5ac6bd7242923e3954b33d4182093d71c6343e3c6bef3df06c613ebd5f0e3f3d250d3ea22b6a3efbcbc53d0eb2333ef8519abc96de363e"
            "f855673e885c4d3d43c7923ee6aec23dc1b438bee079293e65492a3fb638de3d0835b63d0e68133e451ea1bcc79e043f946c63bdd83d34bd"
            "8fa1aebdd7a2663e145dc13e2952693ef397f5bd3239be3d338db63d1c4a563cdbcae73d462992bdba63b5bea0376cbd0fa57d3da39dbfbd"
            "0585dcbde01d05be95d0a13e3a17cdbd531eb7bd43462b3d82727ebe6cb3663e18727a3dc50b2c3d13b7c43e0442a3bcf414903d6ddeafbc"
            "cb0450be19a61e3f16912e3fd968043df591293c62976c3ec61f693f19d51a3eefec7cbe870129be4d9383be2b0e90be8eabeb3d221403bd"
            "3886c63d4a340c3f675280bc435b4d3f5a663fbe5123ed3d3e91263e51c061bd73e3033e496a913c5534163c4f2597becc90ecbc7355d6bc"
            "8ea9e63e45e7debef520a1bd42957c3d7a244fbe0827d73e995efebdf3682bbea1ba25bef0cfc43ea36b393f7e2f3b3ed217863e3d96113e"
            "978e3f3e81a7bcbd6d42963d4d14cdbc368efdbe5ef443bdeeeac8befd15363e03a523be10b836be903e74be985552beb21447beeffa8c3d"
            "a12e93bd3e24813fc6553dbd8f581ebc75d36dbe6d8e7f3e9125c53d82a364be86d6adbe5dd95cbd32b4493dfad40cbfe12b233d36ed2cbe"
            "94d9b33e7ed065be4d34313e3060d73dc53f60bec8ae8bbd0f64773e1977313e2ba826bc08bd063ef0e1373ec69e8b3e3fadda3dcc1c593e"
            "c30f553d69076b3e6dac8c3d5aaf45bc3e0bd23d5c9e063e558a923d8e1beb3eb9fe0bbdc861093e68bcd9bde6f5463e3c3409bda154393e"
            "3fa74a3e78ac523e3b72043e186881be5d04f83d7d6b853e01f5053ea237843da3981b3e59e5323eafd135be88fe9f3e7cc815bf9ad0f5bc"
            "d0a379be50212bbe012ab63efc9995bebb9ab5be8bce08bfc7c878be48324d3efb33fdbe9a00e3bd85d95e3e5456b2be5c809b3dbe4fc4bc"
            "4856a13de622ab3e969d723ea4f967bd78edc13e1456103e2e194e3d9a8204be6129efbde5b5c8be2489debc06ca2fbe8befeabed35bb3be"
            "64a9423e9a0b633e8acd113ea31a8c3e84806b3e29f286be5c91f1bdabdbd23cb134fabc99aa2f3dc8c8653d5927d53d81d9213d0c73ccbe"
            "9f6906be5924e4bdb743a13ed61cd6bc1c51f9ba64fdd7bde87603befb31153ed40a80be14ad083ea4036a3d64f3133e8a985dbd0779a13d"
            "da0f77be019191be951bbf3ecac155bd5f3e47bdf52930be24a8f8be62fa32bebed35dbe834563bd6ca7a5be537895bef14795bea9a31abf"
            "4a984d3df088b03d4c2119bd30d00a3e516906bf68cf7d3d91fb4f3e59ba2bbe31d18e3dfbeef5be8151cfbe98afb3bca2c6bebe056088be"
            "73ea7b3d8deb183ec8b82fbe801b03bfcfff5e3ec4f0c33d0705dcbe7eb7aabe64c339bd24487cbe1d83c0bbc045153e9cb6583e36189b3e"
            "79cc09be013dc13ec24cb73df4f16c3ed13ae63d53ece63cf3eb1d3e3a9415be64c69f3da1e5863e04235dbcb0a9453dada0bebe451adc3d"
            "ec3646bebedeb13e8ec832befe81d23d251191bee7b54cbd35d3793e7420253efcaf81bcaa8ae6bdea43e13ee73c3b3e27e7f0bde634193e"
            "753d63be90a0c2be7d781abe128b9abe29aea4bd9379d73d969ca3beada2b5bde8f1143f0ed7d93c8d92babd7d7eb6be44e22cbd8ea77dbe"
            "affcb63da0bbd6bd1e8a84bef5bb54bed5d011bee3daca3ee0c6803eaf9c06bd2a6cd0bda8380a3e1cc0cf3d5fc9a5becdba80bd449635bd"
            "05e7833d71030bbd1cb9003fdf8e9cbe1b56563e2bcb85bdc0d92d3ec041d1be6c32973e9bf93b3f95a6d33eb908713e664d2fbf266fbfbd"
            "a59fadbe17b0133e5b01533ebbaa88bd17076f3edfdfa5bef4c3b0bec5db6e3d9bd5bb3ee7a441be3dc7c43e594e6f3d2039bc3e5ca295be"
            "0f8e98bef2dca03e3116a6be80200dbff292cb3d9d79db3c4e071cbe1854e13c1202c23d2180213e156e0d3ee3fa883d6c2a90bd0a72083e"
            "1f7eb73e49292e3e2b9109be502b86bbef4a41beaed2dd3db76a143e1cec183ed77ca73c13ee8cbf3cb91f3c4b7e103e74eeb7bd5b0eb3be"
            "0860c83e81c1b2bde97a96bef554123e920db9bd5c1d843c4c80563cac7facbd60a4c93ba5bf02bddcf75f3ed97ec13ce313c63e1334593e"
            "269f7b3ebd3f66bdc677da3d5e0b9c3e55d5573e5c41513db5c5563e3b9cb03d165ff93dd47c17bfe2129d3dab6bb3bd728afe3da3c2aabc"
            "c13c8ebe701261bd45d67a3eec398c3e9e7f6b3d452b093ed846673e8b6a403e1a8a95bed2e9193e1d35c6be0d4a84bce79bf63e2679303e"
            "1d6063bedff2453e247545be54cf3cbe5d5300bf1f8778be10d18bbeb0a993be5beceebe205dfebd4e6b21be0dc5b63c76ae17bdcdf8413d"
            "4902d5be215766be0f459c3de4aa07bf1ed7dbbd7b649fbeccfd04bfdf10b63c619ef6bd604805bf89941fbe397cb83a88f18dbe3f9bdfbe"
            "7734e03dfc6f51be3f761ebeb8e499beb33acbbdf275babe5a3f253e4170303e8026973ec8a964bd817a4dbe4e9c113e67a9603e75782d3e"
            "e27f443d7eb1c6bdc11c6e3edfdfe0bdcc9571bdf2f2a53e29c9d8bdbb7e8fbee738a6be75bfa1be0105bcbe18189f3e01fc04be72175f3d"
            "fdab2fbe683d5bbd93cb7a3ed794b93e2170a6bcb81c973d36fc343fb947fb3e56677a3e3052a23dc1707c3e524f88bd981798bd0a063a3e"
            "40d0033edec86bbdcb01973db8f3f2bca54b313dd3db21beae622f3ea86b71bca53fb3bb9c8c0fbeb32c233ec2833c3d7740983ead64cb3d"
            "779efa3ceaa4753de41edf3e1e57133ec2923c3e8b50a3bd4c20313e70dec23ea09b173b11132d3e357c1cbe7de1913cdbf254be8d02523e"
            "b6c0d2bc18b3c6be162159be3b64353e59032e3eec5f983eb89a1bbe17e7963dd40ccf3ec331873e07b82b3e1180c73ef7f3b03ede4d843e"
            "00fdc13ee5a687be8243a93ed43af5bcd8401d3e293ac8be13346c3daba26a3ecb91933ecb8c143f41b9b53d8f84e4bbd4d021bee041013f"
            "ad9ffa3d6569e83c1f73c2bd285691bdf27699bdbe13193e7fcc3d3e16a0533db5cea23b3e85373e7efac83ca9bb13bdd1b1b43e3cbee8bd"
            "cba88ebd833d08be210d053c5ff715bd7b0eb63d5045e7bd46ef9d3d0a8f063ea6b1ea3c847a4cbeb618413e96c912be3eadbabe8e09e23e"
            "9458e2bdd31f073e2eda763e39126d3f266cad3d3f3d90bdf30db53eda21813ea758143e5a1035becacaa43d486d92be9dbb863d3c73903d"
            "6128a53e009e09bc62aa1dbef289333d130edcbddfa9233d19f126be06b8cfbd466dbebe065524bf842534be54b746beb09e1bbefd9667b9"
            "d9c3bfbd94e5253d6fe01a3ee808c9bd1833023d61c9753e7e909bbcbd07d5bcd7423f3e702e74bc805c50be21fb8ebdaabe8c3e316e753e"
            "8bd535be958799bd2fe4d8bdf40317befd782cbe5d712e3e547eea3cc3b5b7be6f6a24be9faa023f71c813bd6d3cf2bebb3a90bd39e1513e"
            "28328dbd11ba0e3ed07d603e9235803e5f6bb83d0ae458beed6789be915497bdf85e51bcfb451a3efceb353e14dc33be1c1ef93b6ede033e"
            "e4ca413e1620babd940d5c3d40c5c2bc51a7553d186596be851f3fbee311a93c5e3a5a3d2194cd3dd89126bd18188e3d7a6cafbcf41a733e"
            "2a4b4f3ec2058f3d529061bea844b2bdcbc87bba3cd6dabdf63d85be37a71abe8e29e3bd8e318bbe5b541b3e12950c3efe20453e47e3b23e"
            "c9b68abe514c8c3de24b323ed3cc823e8da0943c735c493dc5e5aebd4500023f22500ebec5762d3e4d8f04bba406cf3d2bf85cbde091d13d"
            "249f9c3e0eb812becd9c173e34ee023d79fafcbd20438bbd037ac53efd25f33b80bf54bcc986d2bd0711fdbdbc69023fb49ff23eeb9c3bbe"
            "11fb4ebcb6cd233c692677bcdc1ec03e111092bdfc66443daa11443eac443e3e669c8dbdbf540f3c50b7b43e609650be2c05f6bed62aafbe"
            "bfcc70bed05bcfbe58d2ddbd36e6a9be07e352beddfe243e8251ecbdad3f803e17ebb8beddcb7ebc506fd43e16101bbee66ade3ef3abcabe"
            "b799aebea9c9febe04ae0ebf83d30cbea0b25dbed15a273e21570cbf3991e7be9540b4be18f8d93dcd6896bc2bed1b3e5f1912bf8042a1bd"
            "55a2073e4f3b4a3daacbd23d2dd94fbe1c05963d2b76053c2d6f513eadc943bd90d3cf3e2e8ed7bd23f2d83ebd504ebe308dd43d52011c3d"
            "351a833ec79aa3bd85f2acbefd61cebde889433e98179abc86e8073dce8648bd93f5debd67c1423eefbd863d42e847bcd9ad8abb5a14e73d"
            "15f3d63ef0c57abd9bdb39beb5c74ebe7163dc3daf48dabe3d41a53e1874d7be5f2034bed99e81bdddca1fbe2aa83cbefc4b78bd818f8bbe"
            "879fa5beeac042be68948abd382c253eb3992fbfca9dbebe605f133e62a6e2bd6e1c83bed40497be754db8bec7af13bf2de7dabdc51837bd"
            "a46bf3bcaf3cbfbe9ab2083eb4a49e3d53f6dbbe4c16a2bda67bc03cd76ea43e7e6056be98e5783eabb5b13df5903c3eb6d9193f7e32033f"
            "c277de3da35a913ee781d43b11d3c63d616f7ebeae46c03e27ea8fbca9580f3f1d9942bdbcc6f7bc6b538fbe7e64d03e2a2c073f90717dbc"
            "1842b8bd4e11aabc124a7b3e45ee9cbd2ab6303ed8178b3d55e9c53e93888a3e883eb73db0a1d13d1509033f3f9c663ee654b6bea23f80be"
            "f41f493c12a816bf18cc373e9d9a18be9ac4f6be2bbe97be7a04f7beebdfabbe2a0e93bef11b463f18031ebb25519e3d363edebefaced23c"
            "afd5e73e4895233e6657353df02e43be8d5650bcfcf9ba3ecd84aa3e7adda9be436804bfca8e01bfa0fa84be4c80f3bd25cc06bfc57df5be"
            "078795bec5d26e3c7545403d8c05403e637e20be4832e1bd78ec7a3ee685913e1207cc3db5f4913e3f9d4d3e27dd58bd389d8e3dd6f38b3e"
            "523fd63ec4b02a3e8edd97be086a67be7b0e70be7f5c13be253101be3004cbbdb5fe543ea54ea23c2c0f583e0b6cfb3c13d5f23d3a42123e"
            "370d13bb18c4ad3edbed13bdf075683e0f07983e298b92bc7cfbc93e06466f3e405b513f117ddbbb3e720dbefc9207bf0cc2293e1633bebd"
            "eaf8db3c55e39ebd7fa891bd4fe0043d0b1754bdc41415bde742a73e0303593ec8659b3e4b2c103e30f88ebebf6d133dd157993ea3db1abf"
            "15dc6e3ed9b403bc7bec233e7299273ed049f73d5dac033e4d9d5e3c15c788bea67847be45601e3ef5379ebd4b33b63e02588e3e0e03a8bc"
            "d1dfe3bd1a1b8f3e160564bb0f5d7abd2fe2103c67260e3e38b64dbe15468e3d67bf083f9b2689be69e31abef40292be5d4fad3ec88688be"
            "01d001be292c933dbffb5a3fd2cd3cbe6d4dc53c7ab5e83d41650f3e60d32b3e686f0abd10375d3ec69bb73e4884c23dcbb70ebeecd493be"
            "1015f3bd4f982c3c848e023ea4d3373e479b0cbe560cafbe877c7cbdc56dcebdc28958bec9180a3edd29af3b90aa99be1b7f22beb72daa3c"
            "1a326e3e0d55e6bd16bbf63da74f6abdb760b53b3a2d1f3e10f330bc4819d7beb11c33be11162e3e1756c8bc07e6c43c6d0c913d82909cbe"
            "44e360be1abb073e97a62fbe2a2e2b3d672e93bdd9f5bebc57aeeabe6d7800bed9e6643e05a14b3ecfa4d1bdce20c1bd93ab5b3d9211c1bd"
            "46c082be92f4af3d07139fbe7e0394bdc53662be178bb9bee81b5abd15988c3d828d413e97f73ebd8e5b8ebe36fd333eb7045bbd5e7888bc"
            "d4f710bed4e2133a083521be7e48183bc22aa2bb480d433eb89816bd22a5debd74c4b9bd962be5bbb74ee4bd2273b83d15a1c83e6320acbe"
            "d9d3cabd695545be6745f0bdefa50fbd273537bce714353d8495acbe51554a3d4e69f5bdb2b4d23d1a9ec13c692fa83ee60f203f7f919bbd"
            "7c76253e7788c63e8648da3d1c0e8b3d56f51fbe490ab5be998ad8bbee3b25bee18a94be5dd8dcbe96d1ec3d1fd30b3ef3816bbd44e5b13e"
            "00bb39bec1df863ed735213e5502683e00581c3ddfbea63d8d4e2dbe92b783bdf9ceb8bd8e6fa0bd86666bbd9cebb43db422053ff8a2a83e"
            "63ceaebdfbcb3e3d1623b23d6f01e73ed6cf84bb1ae64c3ef12f9f3de1c51bbe6578c1bd493ae63dc2af00be38d3fbbd830ba73e47c1953d"
            "e1d0ba3e05bb8e3e2564aa3e25b0d43c185d8ebe26558abe5baccebd4616a13d39282d3d9f39e03db36709bfd8afca3da21cd5becc9b973e"
            "a60fc93bf650beba86c6e33e2f7c94be39d69fbd531af0be8126193edc0a473d84db903dcff03abc546ef83dd269283eb69cfbbefd74003f"
            "105e03bfb3d4cabee4d1e23e9fe57dbe27cab43c82842dbd84dac43dbbcc1a3f007d09be51bd993e80ce17bd60c4a03e867fa33ec1a6213e"
            "d150c83d5bafc23d561aca3dce1424bb7083783cb0748f3e76fbc63e78d2aebedbe56fbe52fec1bcb4ab4dbed946c23c60142bbefb2b43be"
            "4f4e54be4b45503d575196bcb33d1d3e1e9e1cbdc20744bdae70e43d11f21d3ed787483e80a4c0be1d4220bef8b5fbbe331c1c3dc4df57be"
            "957b07be78520cbe734621bf3d0939be32f349bc6a4aa23dd7030ebe1755fa3da1776abfd0df083e38e5c0be066ba8bec704a83d4f1870be"
            "0a4409be6084c83de9d5d6bcbf83053e38939cbd0d2127be4bbac33de4359e3d5ce46bbe122fce3d613595be319e36bd503b1a3ea63562be"
            "448f0e3edec900beee17993ea9b8cebdf20f0c3ea4641c3e80e374bd0ef0943e17a8d33d546eb1beab94123e99966abec325ed3d4b4d013e"
            "9458193ec4d10abe9917533e994aa8bd89e280befeb8f2bd6ba03ebcbee3d23b6701b73effc9083f5037aa3e0f18f9bdc04399bdbaefe33e"
            "d0e881be414a18be51d577be76144b3dbddbdbbe24ffc03e383de1bdf91b7cbea6db7a3edaf7bfbd576cf6bba43478be9bd8f43eb5d9273e"
            "b6863fbe699c5f3e0cd5a6be00fccebef271d5bd8b031a3f9266083f696ec33e3f7897bd565cadbe795802be6c610ebd944799be3dc91f3f"
            "72959bbe069fd5bd5cb7b03db5d5c63ee4d16abebf8be3bd53791a3e2e412b3c8f94683e81598ebe1db390be1a6e93be0c2617be60feb93e"
            "71dade3d140288bd2145d2be19301f3eddd7babdec67803da54e013d6c0cd33efbd7eebef49d91bd274cbcbdfb7007befe06803d5278a6be"
            "7ba9b9be621baf3eff04c9bde3af3abec1ba8ebeff06633d4212793d482fd6bdcdad273e8f19bcbe3d51b6bd8f6482be52b08bbecc0edb3c"
            "a6bb453e89e4753db69754be1610073eafa793bc90707cbee2332fbedd4d78be8ea5c1bee69528be3bd2203ee47377be4b48a3be44f397be"
            "b19eb1be09577bbeccf2c5badb2e2d3fd2d6a33e1f740ebf8684c2be8c7500bfe02aea3d5cd5f4bdd88d02beac26ae3d2880ab3d41d8dabe"
            "fb03843e4018e2be10f8703e32e894bd52768abe463ca1be82bf00bec06f6b3e97c0583eb3b1543e9f1c9cbe6939e23d37dc933d95ae793e"
            "942641be3d43d9bda2b8a2be802b173e8c6e993ed3f3a6bdc618acbe23f71a3ec28311bda50a00beb7c9ac3db60d66bbb3e7703e3c5ea43e"
            "2d59883cf303273e96d521be096f0b3e0b129abd37b07bbb18296ebefe2640bdb03e67be522a33bdc489ffbd686c07bee0cb83bdb6b2793e"
            "e54111bec5c5d3bdb86070be4627363f879460be27976e3e74ff64be6ad9c03e95f53fbd2f31a7bc64fa98be2d1cbebecec2a23d1e8887be"
            "e8d038bea00743be0a175b3bd6a2c8bd9218723ec52f6d3d413ec5bdff9687bd969f243ea893ccbd68faa63e3d2d1fbe12eb3cbebad43f3e"
            "985a6ebd2c31293ea3ad14bea3dc783d2a67413e623d6a3dd567aa3d6b5e473dd77a023e46858b3e963b43bdd9a13b3f0f3b00beef24c0bc"
            "b8e3003ebaa2443ed370e63dd746f5bc7099c03de37e2ebed7412d3e08c80e3e06c22a3e366108be4ca2ab3e9c4588be4bcd2b3e10cf453e"
            "8b12ebbe12af6fbd37e373bec04c88bd5382b03dc0c17ebeef6ea2be4b5789bec2d292be2b6f18bef10b72beb5d1ae3d769ac23d48266ebe"
            "6d08c5bd2ababe3e2aad00bc2e2f2e3e9e0aa33eb9d928bedfccc03d5af1943ee51f343ee9eb94be13c34dbed911e3bece559abdae737dbe"
            "192f6ebef498ebbe9ece16be4af904be50dc92bee2f68cbc6728c3bd2299323e5eef87bd1294b6bec4cfe9bd793f333c056611bebf6506be"
            "bd9299bcffb82c3f28c2ce3c2868073d6a36aabe8da31a3e9414453eba591d3db4b5ddbd1883f6bda65ba6bc30bf8abd1dea31beb6db53be"
            "68fa0d3e64aa53bdc077363ef94ff93c93577abe9a39c2bc82a6073e0a78f83cd67d203e6e4faa3dbdb2dc3d653db5bd820e853e50c7f03e"
            "f401593ef494cc3e1fce603ec5535fbd9688dd3e5af3543bf5d6b33ef0b6ee3e482cd33ca275823e02658e3daca1d53e407ec63e2dd9813e"
            "dff52f3e1871f73ec3fba03cf4d940bcc1129cbc172baa3e634a78bbd092e53dea3b283e1c99b13e229a123e7254343effa1cabe83a64abe"
            "43755bbdded2a0bd2ac08c3eeef926bef30c3cbe9ea43ebe9553d3bdd51bc43de2db33be19488cbdba82943c148f6abef634bd3dd1d8173d"
            "944aa23bc55e6d3e499fdf3e445570beaa59023f1aa32d3ee41a803d4f6c59bda1331f3bf82eb6befe7380bdd354883d34d9a1be303794be"
            "0e5c7d3da4b3753ed210803e6ebddd3e04a0533e4e37b0bda9552f3ea7fb06be8f4c5a3ecac5c1bcb67022beb76e953c3b9e093e5abd9b3e"
            "42f7f23c694e8fbd3e4abb3d8d1b5ebd0f6a5e3ddfa358bd3129d7bd2cb31dbf047c05be6b0ba73da75ba63e0494933dc9f3d0bdf3f63d3e"
            "315c70be397a593e4c91e73d8d89393e96bf7cbedee41e3ed22ba13e44c81d3ef9a094be5b6b9d3eb6d9433edd81e33ab7a097be0d02583e"
            "a664a33ecc644c3e9fabba3e9eb0313ebdf4e2bdb02873bdceb0673e2216ff3dd7f9af3e0aa9c8bddd0da43dadc29ebd92280fbd7b42473e"
            "8a452cbf9e9a53be7cdfa8bccc0c9abcc66e323f20248c3ea767ebbdb6940b3dd445aebca4276dbe9b37533e8ca99c3e189ee13d085f9e3d"
            "72356dbe6512363e32bd65be7a879fbc5f9bb0bd56cb003e6e31d83ec31559be818f563e5ccba0bd4adbb93e4fc6183f573224beb00feb3d"
            "c9596ebde325a63de7e328bda9c66ebd44f4d5bbef9512bea4d80e3f1a97e2bd084f493d72ec923e0de40bbc7a498b3cfd9f443e7b73edbc"
            "342dd5be7b49a33edeb14f3bf529ec3e03c7f1bd60cd5c3dfc2789be9e5000bec1fdbebed85a28bd10702ebc444d3abd3059cd3de53e8a3e"
            "3c996ebda7af5ebd37f94b3e972300bdf514933d797f8cbe2ac6fe3e3b188fbd3f1998bdc2da26be708a99bd8a5fae3dca24be3ccc301dbd"
            "99bc18bde87b22be591d9fbeb2a604be1221043ff687563dae07e13e3a50073e639100be8ef257bf37fa623ec2e283bec657e53e77db62be"
            "7067843df98397be5ed54bbeff8c7abe4e1d5ebdb876ad3c796baf3e422d8abe66d1c7bd831d49bca346b0be2afcafbe75baebbd79e2433e"
            "7876983db75b64be57f69c3cdc821f3eff28ce3e82de3f3ef57f7fbe2aab283e99bfe43df90886bed18d7bbde1dc88be6b49a9bdb7aa5bbe"
            "19711dbeda55edbde51a583e53153fbe2c6a853e5d6cd5befe7c24be874024be422603be4c089a3d38bade3c390415be708f943e338e383e"
            "fb14383f5538a63d711518be9e4c403e4aafb73d02eeff3db9d996bdfa56efbb1af70e3d45e3503dc2d61dbe931c97bd79ec00bde09211bc"
            "4a6349be59795c3eb0398bbd6ccb8ebe3b402cbe67b7163d02f222be94c4d13c9d069cbda278343ed91c653ebddbd7bde951f2be82ab97bd"
            "a0fd053e44d8c9bde24f7b3b031c87beb42ddebdfad01dbe4740febd0d9f713d26564a3eb2c915bec47aad3d29df9ebbcf2985be410eccbd"
            "a98c5e3ec883bc3d0ef3203f40c2be3d61dde4bd08b3ba3e6516a73e6e98063f4b7da83ebc11fa3e9556423ef3171b3ed74d4e3d749d8f3d"
            "68a7ea3e1bf59d3e2ffc873e45befd3cf136f03d01cfb03e5b93c63e84dc6b3e559b0cbe03f0393e5688073ed43913bd7afaff3eaf0b37bd"
            "d8211f3e02d6263eb7e08d3d0ca6c43e9447c53db8dd0f3d3c46f9bd169f78bd2dae3fbefc0cd0be3c1c2f3e6ce070be27a926beed7369be"
            "5c726fbd61f38e3d722046beea5ef4bddef00a3ed51876bd2813c3be670796bddebe8c3e1ad01f3ebdc9a13ee5c44bbea83e263f249c6d3e"
            "a94438bd175e9fbc26149abd689d0cbfdd9fe33d07b1003d9f3abcbe147fadbe2f36163d53bc4cbe5b6570bdc0eb173de262b6bdd57ba8bd"
            "7eb8dd3d12c5b13da63572bde96bbdbdbb4d60be1975ac3d6e3c01beea85efbd3fd85cbe6b388cbd24cb18bc185ead3dd00fed3d08e8553d"
            "9cdd17befa1e973d56eb33beb1d3d53d0905403eb470543da5d0673cb66a5cbdb3b09a3d89b1fbbe9d4c483d097b843ddd87ddbdb43b57be"
            "685615be71c3b9bd33d3ccbe73057dbd65732a3d3495b13d07259dbe229a72bd97fc34be656dd9bba7c6c2bdb2d590bc9f4b27be87ec10be"
            "8f8ec1be58f855bbf81272bea0da6f3d8556aa3dc8aa8dbe14a35fbd210080bdada98abe490b0b3ed1078dbe2a713e3dbabe87bea9b8ecbc"
            "9ad6683dc9e1533eaf06143e9e66ec3cc6eab9bc743c1cbeaa9c69bda09bafbd948e4c3cecf441befa1f10be5da657be3789983c5db5d83d"
            "889b0c3dbf0ec53bbff328be555660bd28f821be24b4663edc5686bde6e4b13b7e0f513e03fd55bd77fe0f3e352f33bd43f66a3e630a42be"
            "27801ebe432c1cbdcaa925bee83f61be68aebdbbaad806bdcfd4013e90bda73dec06983e609c14be1362f43d66be613ef35598bdf85e64bc"
            "4f4d3c3e9c76b63c535107bfd1b686bd92842c3e2658233e8c5cb03d468d27bd6d4a033e41a7bc3d9a0f853ed3aaa03d545d3cbd82f051bd"
            "8db7d93d2e06923ac44a563cd5f615bff64e413d7695073e4dfe8dbdba5691bd3e3e263e9dec7e3d6d58f2be5ad1f03b8e2d643e5367633e"
            "0d6005be938784bda5e03ebd87be893e90b4cabc159c89bbb0047f3c398e0e3e4663823e32563a3e454359bd4e32203e9ca79d3e9ecf943d"
            "7912a63e0ff735bc9fb1623ec18298bdeea4873efacf8f3e053e83be1fe09fbebc459e3db8d1303e1f634f3ed9b2863e6e671b3d7e2df93d"
            "7e18dfbdc0b73cbe07c4003e7790f43d509b283e3a6b153d68dc10bec0bf53bdc6fb15bec629da3d6ced803e1a5f9d3c7495183d79bc313c"
            "f6cf623de3c507be25aed13e2df3083f836e30be87b7e53d39d933be5acb143d27bea6bdf0a244bc4e44acbd98282b3e28d8f73d43611f3e"
            "7bc7c23dd9401d3f6ef3f43ae88884bd4e96773d95adae3e4266473ec8edb23e7f3237bed3123e3ccdfb94bd845e04bd67422f3e1944c3bd"
            "2464ba3b5d4918bea0564ebee47ef3bc47fab03d2d0d46bee7a9883ecd9091bd2c18b7bebcab20be7da661bcdaaadebe5c75b93cdaca303d"
            "bd232a3ebb517dbcf96f6ebd611d613e3d9eb3bd1889753ddb116b3dedd60f3ea2d4c43d573689bc2029193e452a843ef701f33dd2fe983d"
            "627832bd35a2363c08de8f3e628b023efb86613eba5649ba67b9ec3e0ad39dbd1b73913ec96f003eaaef763e96e6ae3ed237573e956f4e3e"
            "6765083e1f30033f0807483ea4bbc13b2e11553eca1e37befe72aa3e894cae3ee986bd3eecc6bd3dcb2e2b3d481a24bec6c301be49672e3e"
            "e84aa5bd8616693ee89197bcd942213e63b572be2e158a3c6ee8d83d639a403e7f19643dde1bb73d23988f3e4e849fbea82b983e6671953d"
            "8bcdf53ead79693e3d523abe260b153d614baa3d3156a53eafaf32be38232bbc2b3914bee8e7b8bc6411c43efa729f3d7457823d4e08853d"
            "1a6b233e151bbfbd98a0a5bd08716c3ebea6bb3d5e8b8bbe3277ccbde18a36bec73a93bd167ae03d8868133e8043803e4a3f643e1299a0bd"
            "c06b4ebe6cc2ebbdee475b3e79c91bbed60b41bd1c1437bdba0c81bdf3f04dbecca9023eebbfcebd2f56f53d189695bc7c0ab4bbd25e39bd"
            "b284023ee18481be97a1adbdeb0fb5bdb158063d50a8f2bc4d56a3bde85e933ec797233e0b6e933e61d4583edd53e43da9348b3e4a63e13e"
            "f58db1bc48fdb13e462566bdba810bbe77d6033dcc76bf3c0de39dbe88130c3ed940a73da6c638bd584ca1bbc3dd783e224d1bbeb94485bd"
            "e24cc83d288de9bdf4ebc7bdf4c768be597416be79b5b63e3f879f3eaa09ba3d0579f9bc4ef8fc3d1025a5bd4c5e87bd2b8d413e1a665e3e"
            "178a5e3ede1c78bd683a8c3d7202a7bd218219be0c10d8bdce9bcb3bb5cd803e5a91a0be658a0c3e93697c3db09db1bdb5bd0f3e2e266f3d"
            "a470993ef53941beb53d98bbdf3b6ebe6788383ebb2907beba78b9bdec9c46bd75f81dbed40f7c3c97240b3e343c32bddf15543e7bced6bc"
            "b8f58a3e01c7793c05ba3a39dceefdbc9188adbe2c56e43ec51d6bbcc7f5d73cb2aa5d3e1e3db53e031934bd7d0fb2bd12ab163e9ba4343e"
            "8538083e67bcb03d04c8a53dbc31a8bd73990f3f563d9a3d2c3ea9bd7e41b83e8300e33e92fdad392295ab3d8dbd74be1b3bb23e3a84a43e"
            "d36c4bbe2ae6a13d66ebf4bccf14f63dd56e93beffc2903c50890f3d55c154be64ac2dbee11b653e849f6ebe63d99ebd7ace5dbefc90a53d"
            "9155b43eb0e4923e7bc9d63cc568803e38e97c3ef411463eea88fc3dad64dbbec7113d3ee23908bc5986b3be944482beb6c3b43d3637f3bd"
            "a456433e8fbf023ee9ceb2be69f3f4bd3182d1be3756023f09af3a3e4c8d12be0808d5bee8ef883d99f3843c2fcfe23d8d88833de459f33c"
            "0778f03d162f4d3e383d363ee6acfd3dd7781b3f9de83cbe742a5b3dc89d43bddabf103e8590973dbfb8523e3297993d4585103ebaf4383d"
            "9f86ffbddf1960be2233cc3cc5e5abbea504d3be22bbed3ee8f47bbe0ee054bdbe8f073f664a4e3fe4b5913ecfaf60bdccb42d3e12acbb3d"
            "fce7923e73fb50be3707a93c4a3639bd0bb6e83d27d84a3e8095833e0f62863e7593cabec71bd4bdf005843ec175043ed27f2bbeb3fab1bb"
            "68cf833d082e06be670f243e94d292bd44a84d3def744a3ed5688cbc098c893cae001b3ee9b69cbe6a118c3e2875dd3ee3775dbe40f53c3e"
            "b031043efce224bbcc34abbe23ab973d00e90d3eaaf39b3db5f94fbe5c74003eaa34dfbd05f3503e9598aebc4ed2f13ac05a153d58e1843e"
            "a547b93e483eab3e09c7653ee317073eea109e3ed63708bea2e9c53e97d0023dc7022f3da67b18be40cb3c3e60f5a23ebb679abd6f08b6bd"
            "940cd3bde0b90b3edc42b2bc777e0e3e9307b3bde9dd83bdbae35d3d3c0cd63c8de6f93cba7ab63c6cb7283e72fa07be79d4e1bcae489cbc"
            "7bbffabd2338afbcaa21703e63d70bbd4f1bbf3d84802b3e73f68a3dc6cd51bedc68cb3dd1225e3efcb2dabc5a897ebc12fa93bd0b0d1ebc"
            "de77cbbc987ebcbd3c6eb33caa1fcd3eae52543cc1b1033ce1507a3ed3f0133f03d8573dc88b02bcc2bf0cbeb63003bf45b631bec29f02bf"
            "e116ccbee6aa5abe26c21d3ef63e183eaed5783e7e11693ed520393dacc04ebe268a8abe1e3f79be1f45043eeba866be4710e1bed6a77cbc"
            "258e23bcc0fda4bda43463bef2bd3bbe04070c3d202b84bceb1c9abdb9915bbdcd3862be759087beae47cdbdd750313dae0b8c3e6e6a503e"
            "e5c5593e61ec14bdc700a53eef84473e5ce84dbe883db2bc4191ab3d215ab73e1fb2c7bbffba2bbc0d3203bc826fb7bbd128f638ea43953d"
            "7abd2ebf8cc6923eead0f03d69f9a3beb309dd3d652c1b3e01a6b0be26fe9cbe424cb23df67ee6bd65a018bd110035bebab370becfd63fbe"
            "4d95813e5b993abee1ba5b3e08b375bed9d20c3eafeea7be6cc434be0a46673dd969ed3df0d8d5bd20254a3e2775d43c381d323e186277bd"
            "ec2321be09bc80bd47145fbe2f029c3efc0e793e34a3393e727f91beb4689a3e1347d63eced327be611be93b8aa0bebdfe1d9b3e93390bbe"
            "7afc203d9d0fd5bc8d6193be6018a7bdfa19333e91fdaf3e8624483c27ef133d8e292a3e6f54513e3e15253e1a628f3ebf35ef3e9a174fbd"
            "df2e62bdc29c2f3e5073953e7632b53d345c653d8d074b3d4309e53d17ff2abf0f291d3c79241bbd53e8b03e80a5863d8f1093beda334f3e"
            "c6d97c3ea2a18b3e0cad0bbe1c91073f326db23d317b453d241735be9b76e93d4551afbec7f9ccbda0429a3e3322d1bc75d0f4bd08e7563d"
            "eaedc0be30e3debd7e21ae3b12fab7bbc4050bbf4030d0bee1e0e5bdfe5a10bf214a103d18378dbb816e42be4e2e1b3d4c3cd4be1177c6be"
            "bd605bbea287d1bdfc22d23cec7fafbec03e0abf3e68b4be1320a8bd65c3a4be773321bd87c9d33c84d784bebe9699be92fa44bdf7dc12bb"
            "a3f80dbe274663bef33482be27f20ebeefe7833e7bbd853ef07a803e38bbb93dbe2508be4bd4063fa1eae73ea080fa3ee45b433eba049fbd"
            "4e47403e23783d3d32a9aa3b7e1ad93d52dcb33d52c29cbdab198dbe771c72bea219a5be77e7913d9e6b70be668acdbebd391ebd58f160bd"
            "043b613d2409b23e83b736be4496e03d6e59003fc2a9e03e"
        ),
        "<f4",
    ).reshape((32, 96)),
    np.frombuffer(
        bytes.fromhex(
            "09687b3dd00baf3dc664833e86a1823d5c300ebe63b3433e1fdb483c9394153ed2fd8e3d54754b3e7bdddc3c43e5813c2a61193a827e053e"
            "ba6f023e874dfc3d11c5033dc1fe1cbe0721e1bdcc1e9b3cce61d1bc26c7e4bc797aab3ee069dabd7b01223ef4ed493e1953983d3d77cfbc"
            "8c89ecbd5e17b23e2483393ea1562a3d00007f3e67ae0a3e4680b33d9f3d283e5c9aa83eb8c9623e9dd149beb40d193cd573fa3dce3dc5bc"
            "0461263eeff98c3ef26d5d3effe2823d46d4d13eda94223d513aa13e6585a03e97c5bd3eccb455bcc31c5cbe025f813e31121c3e536e25bc"
            "30bc493ec62638be639e8b3ef64f8e3c43c4ae3ef55d1ebd8322ac3defdb3bbd652c6fbe2d9762be8c53173e0c9aed3d1b6747bdad79023e"
            "c96f4abe95788e3d2d9b273e4780033d1b6b723e18659c3d92f86a3de864e5bd7ae9123d06b8ef3de9cb2fbd0f1081be2ccb02bed75feabd"
            "3c0849be0eb8493e1c7499bd76e2dcbd0b48413b69c99c3e7f10f23df1ed5a3e05fdd9bd851b273ea15101bd361d7e3e"
        ),
        "<f4",
    ).reshape((96,)),
    np.frombuffer(
        bytes.fromhex(
            "d3fb63beaa5e7ebde05f9c3d812b2f3ecb75f4bd7a88443e93e5d83c68de643e176179bd7eb1503eab26883e2d6808bdf7b2b0bba20e143e"
            "6e28fb3d3ec9a23c16ca18bd0e8e4a3d40bf65beb978383d5dc9ebbda7f1b93cada30e3db73eb43c2e8d253ebbc99fbc5e644e3d99a8d63b"
            "0df68b3de607c63ee0b3df3d6b2b143e007b153e86a5433e1b181f3ee997ae3eb57fb53e3618d43ccf5224be8b0f09be37c9643e4d0bfb3d"
            "58e1db3bbd203d3e184cf93d5e2ea6bded24d63eebfed03db8a4a13e0f3b9e3ea2b7bd3e6b9a13bcd2feacbd5fe70e3ec39aad3dd8380cbe"
            "0dbf8c3e7a14eabd709e5d3ea9c6393de039963ece8dfc3d35dd713ed7169abdd6671bbec78e80bdff9d9dbd2247973c589fe0bcc862373e"
            "3b8d983d04d1733e8b00873da348473ed09dae3df9a09cbdea561a3e006ee23c0b8d803ee7c4aabd1bfd0f3dc93eb13d295218bd480282bd"
            "fd1204bda029053eb7f7c0bd003275be3b0dca3cff48583c3a4f4e3ea5eab13da60b103e6b688f3eef511d3e54e4a53d"
        ),
        "<f4",
    ).reshape((96,)),
    np.frombuffer(
        bytes.fromhex(
            "424741beef11ae3e20407b3e9b511f3d22f885be4ece84be65e1b53d1f40ab3ddfa3d9bda9bd4a3d2ddfea3d400c603c0846c23dab02983e"
            "004c40be317c203e780207bd4a556a3e0aa5f8bd42a7e7bc19daf4bdbc9659be80416ebc8090f2bd19e706be329e0b3e0715273c1bc5473e"
            "c63208bd9468b13d9138f1bde65d553e3ba5ebbdd912bbbd77b5963ec5489a3e997a293eca53c4bee7fc6dbe9108fd3deb501e3e88c5d0be"
            "de31253ec38d95bd0790f23b8d64883e0bdd78bdd7610bbe28f0bf3d14bac73e28ff16bdb1089a3ec1d815bf73e240bf7719b7bda1dc03be"
            "754cc7bd7db1173e4935ee3eec7637be1371113fd38917bea076efbefa77403e349919bbe8599abe8472efbed4c5363d9b8d683eb926f4bd"
            "072e2cbeb25def3effeec33c5af31bbe650032be0bb04bbe953cfabdd5a7babe28c808bdb6b7c23dac46f13d6e4c71be4a165c3ece5e45be"
            "ad02823cb1e0df3da425983db60f463e3e340d3e62b3b03d9e3b9cbc40c0413d8d7b453ed726b43d19578c3deaa9c0be3859893e6ac9fa39"
            "f66406bef5aa10be84130e3e4845d7bd7b7cc23da2f8ef3d72244a3d8903d33d10488cbd3b8b6cbeef215fbe507b79be5487363ea8c2143e"
            "82de46be1fb047bcb3ed783ebe7593be123d34be185119bd487d293ed5799fbd55d9323ed9dda8bddb50c3bef1f58fbdcfd4a2be46ee6dbe"
            "c44a853e177b743cf2c6923e4a8aeabd798878be23ccf6bdd9f93c3e49a6373d228b0c3e698892be0d5b473cebf90bbd126159be94f3813b"
            "3bf660bed9701b3d740f183e93b4963b98c842beab19c8bdb0636b3ebd381dbe26ac85bee7f503be03981b3dec0285be4c3c203e9eca743c"
            "1a01d1bde50843bebc7432be467423bea9b7d33e8aa60c3e41cf223e537bdc3d45f93ebe6001dd3b2658763e5cfdc7bee201c13d7e5c37bf"
            "706d3c3e434fbebd26f7933c4b7034be5a992cbe64d75f3ddecca0bd76c0963d76b48a3d23cfb03d805f4a3e956627be493e2fbe0729a8be"
            "b8b8ce3c08f986beb2319abce35fdabd97c69abeba65fe3d5dbb48be4f550abe0338533eafff903e68e215be0c758cbdae146b3e92d5a7bd"
            "dcc150beecaf953eac0371bd48c61a3e7ce631bdccd340bd3fa0383dbac5163e90fa52bd3d5e1dbd0cfd8c3d617050becac66fbe371e10be"
            "03e84abd60a2d4bb05c7633ea606523ed12dabbd27c0303e983869bdbdc2b2bdbf54cebccbb74c3d17507e3e1f67fabdbbeb0a3d41cb903d"
            "a2f2633e461e4abe080c723e109abd3d70d87f3ed3be22bc54ca59bd5c8968be68823dbdccfb8ebebfeffc3dcd64ebbd87d92dbe9ab085bc"
            "a01fd7bc6c73eebd8f6958bd4451033c7fac493eec67cc3da27c0cbd846df7bc5c47583edd509cbd4368193e7cebab3c9ba358bee36e7dbe"
            "ac4c23bd23b857be8c02f7bc2d64cfbd310e213e3c8007be5a4993beeb9f5fbe1a3c7b3e596d1e3e4521d33af4ea09bf446ed63d1cf392bd"
            "aa890f3d6f495ebe580ac93d071c59be2f87d9bd8f6a363e1f9b133d34d804be050c743ed55385bec7619abe9ae3d13d1513223eee3c8dbe"
            "1d95b3bc5f8d0abd5a4a6abe6ba68fbe5cdc3bbed552b0bdaca24e3e8260b4bd45a547bde6086b3dcc3c07bedd88c0bd009d2f3ede5f8bbe"
            "b8f246bed1c9053d5479f53c48c33ebe486cb33df9353a3e0e7e8b3c8c4747be59cb41bd79b5623debc38c3db85dee3d4cfb2bbdfdfda43a"
            "fcfee6bd2e1fa8be4603febc1b2fd83dece1263dea318e3ef2a50fbd79b15cbe849b7a3ea88b303e7bba7cbe7f3f81be59d76e3e965489bd"
            "89d90d3ed5aa00bed602e9bc6ee410bf5364213e4ed3273e3646d3bd2ac8663e079e5bbcdee0cf3ccd434ebce9fea93d3cad13bedf29d13d"
            "175d953ac098803e2fe0c0b839d894be2d8b3b3d39ed32bdcb2cc0bc9850703ddb6a083e85a802bd190832beeea6b03e8f71803db5b6be3c"
            "3856c23dc815223ea29e413e4276763e48789cbe4efba1bbc20fad3d635162becdf74f3d9e0ccbbd1876ad3edf90aa3dc1784bbd04f63e3e"
            "98bfbbbdb730483e90eb373e47890f3e993716bd3cdea3bdb56989bdf996c6bd395eaa3e38e604bea96681bc574ce23dddf661be2680f63d"
            "99b1943d05d0f3bdb010283d95462bbd15e8ed3de8111dbce63a803c5ae45ebe3e056a3d23081bbd9427123e24348a3ea02a63bef4a3273f"
            "b84b99bc4b8937be5e858abdd889c5bca3048f3d917c92be6cad383efc3b013d4aee24bda5e094be3d3b1d3ebeafa5bc1867be3d110faebd"
            "7d206e3d84b8743e1f03033ebdef213efd08f13d93b5efbe2a1eb93e9f1d153ed1ad50be2cb3a8be002bb7bca09249bd89dc9d3d12714c3d"
            "627633bedaf37d3d9853d63d993213be6dc1b3bd1581973ee842f33c9daa043d407822be0668103e26ef413de14a133efe9599bec43dc33d"
            "6b7d093dface4f3cd45e5a3e2b6aa13e9d698c3de67abf3e87e800bd4aa6183de87fe4bc2cea9b3e353635be9d26d63dc5a2263e0fa7e9bd"
            "7c5e053e891d43bfa16644bdfbfb6bbe1447053ea552033ec3da153e9268b13d3497243db210eebee6a800bf110bcbbd5241cebd8e9c22bf"
            "8093553eeb28d1bbbc0ea7bd692871beb0a1aa3d7304233dad0b253c6c6c073ed2d0e9bcdfadaebd71864c3eaccfc03c299139be9a0c8dbe"
            "e31a9c3d85ba14bd75d59d3e178bd9be669d26beda99df3dbe08703eb9934a3e8bc70bbec3b31dbe9fb6f8bd70f8d13d86fcb2bd885e383e"
            "441c183e96e6773ecea8bb3c15d3973dbd2062be68bcb93dbfb5d63ce1ed053ee7d2bebd99d2bc3d8e2af23d10ab8bbdbcdb5f3d72e2d93d"
            "7689fdbd2329d73d59648f3d7ce95a3e040b50bde199273e0be8febd24d9bdbd6e13cd3c738b1ebe8e8a95be183f41bef8e21f3efe571cbe"
            "885d5d3da2cabfbeb6b2a83d4b56d7bd4f57453d779a8cbe4c9552bdd96a82bdce07013cc15de33dea5824bef5a083bec88caf3c015824be"
            "91e924be8e2ddfbd2223c4bdbfb88cbe3f9b113ea86a37be273be6bd332186beace88cbe47fbd03c07fda23e1016ffbd4cf90b3ee5cf883e"
            "1f6e67bdd81ab8bde4dbe4bb4213eabe9930fe3d9e7a60bdb09a8c3cb014a03e1261573e3a07a83da6d9003e5b8ae03ee68c6cbe35c3c0bc"
            "7005743dcd62f43d81a085be9b7785be1cc0c2bc1519e1bd31ae11be3c083b3e1fed67be3bfdb93b30b944bd204f7c3e47e9bebe478221be"
            "a68145bd3e72193f482a323d33d6163e1b1f69bd0e820e3efa78eebd9d024abea920553e7a7604bf11f0fabdbb2c27bd414a0fbe37b80d3c"
            "09f5d3bccf733c3e1bf549be38eeadbc098f823dd5a8273e65912abe4e20b23d868fdbbdd4db9cbe85b2a9bc8cde52be90d218be2cb08f3d"
            "00b191be0442563e1edccfbe019b0c3d1cf7933d42dfcd3e10b65b3c1010e5bdf1dc393e2f692a3e6bbf703d800aaf3e7b7475bd5ac963bc"
            "c9ce833b835d3c3ee6ce72bc2f36bd3d0db584bd595ad9bdff14d9bd11213abd6bd419be4b6877bc1f6a413c66d0843eb6dda6bd881d243e"
            "35018ebc25aa0e3ec90f60bd826ea0bd4e568b3ebae8b43a126d4cbea004f1bd3b980c3edd63e9bc0a6042bd122b5c3e21b94c3cdf1c25bd"
            "e70466be68be273ef89eb5bd8f9e423ee08d913b924ae53d71ff343b9079a03ee5b64dbebd0d1c3e4c893b3efb9107bee079133e33ead73d"
            "326206bed82b1d3e58ffbe3ee4a0af3e516329be10a19f3d2a7731beec060dbef528a5bd0bb67bbd349a903e4234733e97a123bed30456bd"
            "7a229dbbc920493db57fd2bddb2cf0bd4e6e233dcfc310be9309023d378f1b3c995ed03dacdef6bdb9bebc3dfc7208bed7b0353d09db58be"
            "63563c3dafa1893d61b70abe06af18be0105c53de6d258be3ef3103d9012053e19fd3e3d9bda05bca2d90c3ee06550becc8c313d5c1568be"
            "2c879dbcc3a997bd5031563ebec2fcbd30bf13be35fd353e7e572a3c322e0a3d986bb53d5ee88e3e8c1f39bebc2f223f991383bdc543c7be"
            "2da55bbdda6afcbdff94263e8f59f1bd07f9843e1c3d95be6c02473e8d104fbdff8a03bddabbfd3d1acf973d0266f5bd2a32a83ccc5bd23e"
            "ecdfa73da4852bbc9f5a013f5c055abe3b31993e743bdc3dd16cbabe773e34be1e16f7bdc7d51bbd3494d73d3ea3f23d820866be7856513e"
            "b283963dc5ed7c3e5c20cdbd11eea53d282e81bd55d7b03de5df1a3c9979053e3424113ca343ad3d957867bd791fa9bdc3e150be994582bd"
            "86d62a3e061fd13d973bf9bd5120a43d73c1cebd35c84ebd9ff3853e82c3243e3b5fe63d606c983dd9bf19be1664d33d83c8b0bedecdcdbc"
            "25149f3d5c74243eac5247bee09170be9bcc97bdfc06d33d0f44153ecff2f23d1878053e8361f13d1492263eef36423e247f85be462125be"
            "cf0a853e9f55a63d3115a6bc7070e6bde641c0bc9353453d87e4efbd4bf1383ea4a33dbd67fbca3cc3a5933dea8efa3db54d5bbdf830f03d"
            "dec66dbe0d697ebc40743b3e113fa03d55fcd23d2c7c0b3d45b26f3e291427becea0c83b06da3d3c82f013befa15c73dd2ef9ebd65b4303d"
            "f1421fbe285b043e9d4ce1bda3150a3d3e6ab4bd0eb1c03da7fc8b3d18cf84bdad620bbd423fef3d39607d3d05059abd07762bbc1db4b9bd"
            "aaed1a3d50dee03d31b99c3c6358b43d56a3a03d13c0c1bc3c1d533e97ed5bbe82cb60be3e9359bcd674943e320b123ef09f533ded2ef73b"
            "36fb35bdd7ae6dbe8beac0bd70335dbed50659be6e1b99be4361883bb04f5ebeb3e43cbe6ac251be2dbb413d81c49b3d810b10bebaaa09be"
            "0bd4573e2d89d5bd7d9a8f3efde011bda73c63bea0f79bbe5103c03d8d320abe3ce9873e72aeb2bd476c913edc1d09bf29d2e3be0bc519be"
            "9824703ea22918be5637133e729b07be14d6dd3b2cb0ddbd3047f7bdb5c0b9be244379bd1b9ff4be3b42223e6ab7e23d7855f9bd83a7d4be"
            "f7bc9d3d568995beaa61b2bb6e0d3cbc0826d83be12382bedae9ad3dc7a602bd82c68bbe0e7d353cf47215bfcbf787be5b28b43ecb8125be"
            "7cbb073ed4ce0ebef39e783e67f255be06611abc832f81be7d6a87bd560a8b3efc4a1bbe45d5a93efe43163eb017b2bc2b2901bd95d55d3d"
            "98f10ebef9218c3d7194433eeca2413e676f893d15b2fc3b446b353d991c13bda5ff923d050be8bd3698c03d34fe90becf2e95bd2f75843e"
            "191ec5bc1d2b973d3ad72c3e510f843ee3e66b3ec9ef663e75f2fc3d9b2493bee8cd6e3d0d0ad9be387ede3d0b2a19bebab90bbd533fe93e"
            "38ff823d55592cbe076ca0bd5588aa3e726c813c035a6d3dadd5123df3ed673d9013ec3db8efc8be1297353e4c4d98bb4c60353e75d878be"
            "1e05193eed7da2bdba58f4bd4ac3af3e504397bc3364463de93f5a3ec6c0823ef734c33ec76146bee9ea82bd89f2d9bd1b1c3b3e5260833e"
            "8f658b3e17cc513ec28ba43eb893a63c4f1a91bef9c787bead6cdebd35c804bf879303bbdd21843e9933ca3d99ca2ebe6031a1bbacd7ecbd"
            "5f5b593dc5f9aa3e2776553dd266b33e6f0b84beab05a0be373fe3bcef62c13cffec9abe30dc73be97ec163f49fb23bed9f6723ed25b63be"
            "47874f3d837a083efea79f3e6a08fabc0d112e3e94a4783cde8b373eddb938bee3468ebd40ee81bd7b50083dc6dc63be063a743d3441363e"
            "5780173ea58ba03d8740463e8e741abe82b1a5be9ad272be44c0053e2494643d9d435a3e6663643d7e02df3ddb8827be3d5e4d3d6703c1bd"
            "eca5753e94b145bc"
        ),
        "<f4",
    ).reshape((32, 32)),
    np.frombuffer(
        bytes.fromhex(
            "bcd19e3d82e2f6bdd4d917be9d482cbe4598b13dcc40dfbdb427cf3d4c5559bd8826d43d574c6abef3cf55bea48fee3d6e6d33bd70cbe5bd"
            "37d1073c47c4ec3dc26ee9bccbe4cc3cd912143e484d39bea3c4d9bc737aa63d36f94a3d888375be47862f3e35045ebe598a12be5f65e3bd"
            "a946f93d1343c5bdb5a6b03e8519473d"
        ),
        "<f4",
    ).reshape((32,)),
    np.frombuffer(
        bytes.fromhex(
            "0d9064be0e605dbedcb8c3bec50a52bd8baceabe754ab0bec1fd45bde185b23d3fa26cbd49a9ecbd580cd2bc6a305cbd4a6e6f3e5e69f03e"
            "54820ebe54c6873eb24ad33d1320943e900825bd62315d3d17eea83d2ad328beda9d3ebd98f8cabdc4afa63ee136423e2f8b46bcb8fb033e"
            "6f19803d5305863e2a6a0dbcff49a4bd754a47be64e9f33dae25f83c04566d3e01e9133ebc68813e9f75933e4d774c3e06d5a83ecfa9803e"
            "aff798bdaaf7afbd9783b53d96de9b3de61d133de2cf633d71c55ebe750aa3becda69bbefeb7babea73dbdbdf5d586be88021e3c28f7d1bd"
            "4fb9773d909b803dbee975bd0c3e55bb5ee6b33ec59c00bef39b833d97809bbee71061bde3b1eabe98cd363ec1c8773e5162ce3c4505773e"
            "7e20543d3daf863e407062bdf42d39bd0822babe043323be471616bf6822b8be108a4abdfe069ebda0190abdac70013de0ec21bdd87ccfbc"
            "7222cf3e68358abd10aa7b3e5e975abd26c62b3e09213bbe9268443edf814b3e5b7dd33cfdc8603e7365b73d7c87663ecf3205beff76f6bd"
            "e7369bbe35612fbe08a435bd7f4690bd4bd9ca3cea97973dfcc503bd6efb2ebe727587bb39af0ebeeb7cf43da8f9083f03be3dbeea58303e"
            "37fb75be5a38b23d5186bebd395928be71d4853d1a2c31bdcbea6f3c6b4752bdbfeb013ed26d903e6b22923d546bc43e6e966d3eb260e63e"
            "e782223db84dd3bd0dd1f9bd3f41373d56f6ba3d98f1903d463bc23e7cd6dd3d320b433ebb9f6a3da466e2bce2d096bd89da4d3d0d06493d"
            "b99c0a3d72e00abe87192e3d56e3c5bdf67c113e9716603eea1999bc1398833e6432803e6a02bd3e372320be4ca824bec2a4f43d6ad65ebd"
            "913980bde8f0c93d4cef413ef634bc3ecced90bc3dedc63ea74a1bbe5f5fee3d1b3b9fbd4b35a0bc32da67be9098cebd95cc8dbe7a5e97bd"
            "8c72333ead81acbeb223c2bdeb3df8be44b19ebd66ee09bfc266983dfa7dc0bcf1398b3da15697bd1dc877bd5e32d63c37ab37be7d40ce3c"
            "41c2c6be657a43beb85603be1fa60fbd72069abc18af103c3b39c1bc679d6bbda1fedcbc47e5a1bcd762123e0af9483e3611f13d0602ee3d"
            "66e1b93eab94d23ea5db863df502e0bdafdca0bd1d15bebd4760b23d4205d23d2e150a3e842a993e0a2be43d2dfd5f3e2738103e665df83d"
            "293abc3d52a2b63d995582bd72cbdb3df3d92bbee220a9bd9f5bb2bd07dab2bd5a143cbe5276bbbeec45d0be0bb14fbe3d07f8bdfd1dacbc"
            "37a0bdbdcf00b73dc7e6c8bcbbbb323dae46443e6e8f243deeac953e9a926a3d613fb03e3aeafa3d528cf33dcfc98c3d0969753e70f7493c"
            "a0e7363e8d63923cbf3fcd3e8b8fad3e4f08d53cffe039be9665d5bdbdb2d6be1559fe39f827bf3d87fee9bc13a5d0bb807827be3c56a5bd"
            "8428b53ef1008f3e44bd31be23b8c4bd461a11bf0e901cbf8b301a3c0c8dd0bc192313bd37a7033d44e4163d8b7c89bcd3131bbe4b08b0bd"
            "a99a34bee65791bea4e863be1aa979be446c173e4a80423ddfa7073e198f8dbd74322cbb77c32fbd023bfebcde85a33e068a4dbd651d453e"
            "a5b92d3e8d91993e5c342b3e8eafe53dffb2f93d09e2bdbcc22293bcf12efb3d6672ffbd91d284be08c25abe4afd93befaacbcbd775ec2be"
            "b2b6db3c3729313df62638bd3b85f13d78a8213e2aa7813def2bd13d06dd293c58121e3e455361bdf5e8683e375b263e2cd2073c7ba2c2bd"
            "604887bd964b073d4fed673e285bfb3dd59da438cd029f3e815c7e3de471433e7dbd503e3271ba3e297f75bdea9e25be5d0b663d8cbac63d"
            "a7bf803e729f0c3d68cc3a3e3308c13ed564cc3c1407053d59f6223ce1b4b53d115b66be68ba51bec54be8bc93ea44be4041873d218729be"
            "70488a3e565337bdb009233f04eacbbc26b5ae3e7d25c6bcc4e65cbc7f52373d832e853ed479b1bdc08c953d360906bed6a7803ef31c443e"
            "679d87bbbacc5f3e4ab0c63ed1fe883e3e55d13d8938afbd18cce33d77ebcfbd85ba203cb016133eafcd10bec94c11bb2318a6be5919c6be"
            "a49a0cbfdcfbf5bed1c8013d0cb95abc27763d3deeed0cbd35070f3cd2b57d3b39630dbf75f44d3de1947dbecf0ba63ecf4287be98ef933e"
            "82359fbdb921a8bda19928bd2da5cbbdcd3866bdd9ade6bd"
        ),
        "<f4",
    ).reshape((32, 12)),
    np.frombuffer(
        bytes.fromhex(
            "3a93983c02fe7abd08745e3dbdd537be6df9abbdc06940be08d1dc3d2ed988bdd035a93d87519bbd805221bc9f7c9f3d"
        ),
        "<f4",
    ).reshape((12,)),
]


def market_slice(obs, state):
    features = []
    for s, sc in zip(state["symbols"], state["scales"]):
        size, unit = sc[0], sc[5]
        book = obs["books"][s]
        b, a = book["bids"], book["asks"]
        bid, bq = b[0] if b else (0, 0)
        ask, aq = a[0] if a else (0, 0)
        bd = sum(q for p, q in b)
        ad = sum(q for p, q in a)
        bg = bid - b[-1][0] if b else 0
        ag = a[-1][0] - ask if a else 0
        w = ask - bid if bid * ask else unit * 3
        features.append(
            [
                w / unit,
                w < unit,
                w > unit,
                w * 10000 / max(1, ask) / 4,
                (bd + ad) / size / 6,
                (bd - ad) / size,
                (bq - aq) / size,
                len(b) - len(a),
                min(bg, unit * 8) / unit,
                min(ag, unit * 8) / unit,
            ]
        )
    return np.asarray(features, dtype="<f4")


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def utility_step(x, state):
    # Один шаг GRU и общая сеть оценки для всех акций.
    a, b, u, v, c, d, g, h, p, q = VALUE
    z = np.clip(x / SCALE, -6, 6) @ a + b
    z = z * sigmoid(z)
    old = state.get("hidden", "")
    prev = np.frombuffer(bytes.fromhex(old), "<f4").reshape(z.shape) if old else np.zeros_like(z)
    r1, z1, n1 = np.split(z @ u + c, 3, axis=-1)
    r2, z2, n2 = np.split(prev @ v + d, 3, axis=-1)
    keep = sigmoid(z1 + z2)
    proposal = np.tanh(n1 + sigmoid(r1 + r2) * n2)
    hidden = keep * prev + (1 - keep) * proposal
    state["hidden"] = hidden.tobytes().hex()
    y = hidden @ g + h
    out = (y * sigmoid(y)) @ p + q
    a = np.exp(np.clip(out[:, :2], -40, 40))
    pred = a / (1 + a.sum(-1, keepdims=True))
    return np.concatenate((out[:, 6:] * 65, pred), -1)


LENGTHS = (2, 5, 10, 18)


def token(values):
    z = np.moveaxis(values, -1, 0)
    # Объединение агрессивного потока и небольших лимитных заявок.
    sign = np.clip(z[0] + z[3], -5, 5)
    count = z[7] + z[10]
    width = np.clip(z[29], 0, 3)
    return np.stack(
        (
            sign,
            z[1] + z[4],
            z[2],
            z[5],
            z[6],
            count,
            z[9],
            z[11],
            z[12],
            z[13],
            z[14],
            z[15],
            z[16],
            z[17],
            z[18],
            z[19],
            z[20],
            z[21],
            z[23],
            z[24],
            z[26],
            width,
            z[30],
            z[31],
            z[33],
            np.abs(sign),
            z[32].clip(0, 5),
            z[28],
        ),
        axis=-1,
    ).astype("<f4")


def pool_block(total, w):
    # Одинаковые статистики темпа и направления на разных масштабах.
    z = np.moveaxis(total, -1, 0)
    vote = z[0] / np.sqrt(1 + z[5])
    tight = np.minimum(z[15], 1.0)
    large = np.minimum(z[7], 1.0)
    return np.stack(
        (
            vote,
            z[1] / np.sqrt(1.0 + z[5]),
            z[2],
            z[3],
            z[4],
            vote * tight,
            vote * large,
            vote * np.minimum(z[12], 1.0),
            z[5] / w,
            z[6],
            z[7] / w,
            z[8] / w,
            z[9] / w,
            z[10] / w,
            z[11] / w,
            z[12] / w,
            z[13] / w,
            z[14] / w,
            z[15] / w,
            z[16] / w,
            z[17] / w,
            z[18] / w,
            z[19] / w,
            z[20] / w,
            z[21] / w,
            z[22] / w,
            z[23] / w,
            z[24] / w,
            z[25] / w,
            z[26] / w,
            z[27] / w,
            tight,
            large,
            np.abs(vote),
        ),
        axis=-1,
    ).astype("<f4")


PATCH_MEAN = np.frombuffer(
    bytes.fromhex(
        "2bb2b93a996dbb39d52a5a39650bbd3ba65c6f39aa8666b819d2853911dd90b9f8da883f5704ae3c4dd5013ea32c223d983d503f6ec72a3f"
        "05d09e3d1499873e214e673e0c3ba53efb0db63c610c7c3d3674e33caaaa2b3ddf41403db9753a3d0710613f36051b3fe5d05e3ef4cb603f"
        "67fb453fe0eb6f3f3dd749bd2737093d4636f43de6f82c3f61be3b3b75fe533ad64f043a678b6c3ccc18133a279d473a657c083a5745d139"
        "291b8a3f05d05a3dfad0013ef328223d6f64503fe8d32a3fc5c69e3d638d873e6dc7663ec4d7a53eac13b63ceefb7b3d416de33c66a02b3d"
        "f7de3f3df86c3a3dee5e613fdbc51a3fd3b95f3e11a4603f0aba473f5735703f3dd749bd7ebc6a3d5cf7223e2212863f7ec98c3b09858c3a"
        "f2938d3a0db2f83cd141853ad013223b4c10983a6a79fb3aec7f8b3f9991db3dc7c7013ee72b223db786503f87e02a3f2b979e3d738b873e"
        "664d663e485ba63ec711b63c00e87b3dab69e33c2e942b3de1343f3d945f3a3ddb66613f62b91a3f6023603eca84603fbf87493fdf1d703f"
        "3dd749bd7186a53d7612503ec8f1bb3f66ddc73b4304db3afeccfb3a5b166c3d23a0ef3aac97833b4671a23a7725b13b3f428b3f31fb3c3e"
        "7cb3013ecf1f223d5959503f29c62a3f6c7a9e3d23d6873ec949653eab37a63e2502b63cd9b77b3dd054e33cf3712b3d39b43e3d9c3b3a3d"
        "aa4f603f0dae1b3f8ad55d3e4eb7603f7623493fc7786e3f3dd749bdff19e53d3a25893e43e9f73f"
    ),
    "<f4",
).reshape((4, 34))
PATCH_STD = np.frombuffer(
    bytes.fromhex(
        "c6ca633feb8ef53e9a99193ed45e413f0dd39c3e8d105c3e2a17d83e634a1e3f73a0623f9a99193e7a3cca3e5cdc553e79a11d3f68bef83e"
        "17ddb63e5dedb73ebd23ad3e6202ee3e9a99193ecb64793ea205273ea8f9863eb322243e34c8523ed604033f0a4cde3eaec3bf3eb217903e"
        "b1b22e3f79977c3f8d4c393f9f41383e3ceda53e0139143fa81ea63f9f982c3f597b5a3e4ab49f3fa89a013fc7f1d03eb7f6313f3008923f"
        "a9e1483fae09553eca1cb53e096c3b3ea664f23e1c81c53e4e12a23e42417b3ee2326f3e87b5bd3e9a99193e4beb523e9a99193ed70d5e3e"
        "9a99193e9e67303e2489e33e01a4ba3e5f56a73e6113883e17870d3f452c723f8d4c393f83026e3ed24bbb3e2c2c443f7c28de3f8b18613f"
        "91579b3e263cea3f7a423e3fa0ff1a3f16d4793f31f2d53f102b3b3f1a0a943ebe51a53e55632a3eb573d33eb114ad3e41ce933e440a413e"
        "f5d0383e5fb9a73e9a99193e541a3c3e9a99193e6462433e9a99193ec9941c3e3519c73e05d09e3ed506933e58f07b3e046af93e2fce673f"
        "8d4c393f5b8d8b3e5304ce3e99e86c3fae700b4085798b3fd5eecb3e345721409d15833f16194d3f1f0fa23f705a0a4072ad2f3f59c9bc3e"
        "1837913e9a99193e7760c13eb2819a3e2a8e823e20f41d3e9a99193e061f983e9a99193e7023243e9a99193ee0052a3e9a99193e9a99193e"
        "6cdbaa3e026a863efc3f7d3e84bf603eb241e03eb2075c3f8d4c393f1762a13ea0bce23e9e757f3f"
    ),
    "<f4",
).reshape((4, 34))
PATCH_WEIGHTS = [
    np.frombuffer(
        bytes.fromhex(
            "12831cbe64904fbedcf32fbda5840ebef96c6fbdb231fb3df57a0b3e25c1dc3ccddc03bd05d70ebec565dc394b4f403e3234303e176b97be"
            "e34654bed4eb5cbd83e17ebd45bf8c3ec319093d46ac3dbe0b32813e60fea5bed8fda73d2286393ea4be0e3d7a625c3ec88510bd6b9219be"
            "47c5abbd6500d33d8565803ec2850fbdbccb213d992552be9a3758beb632bfbd6f2b853ebddbc4bd4aa00ebe761e72bc9b3d2c3df187073d"
            "9ed391bde176e4bdbe24c9bd366a7ebe22ef4b3ca080fa381ad48fbc5470d3bd6116aa3e41b9873e63e1d7beff536ebd71a5233d36e8ee3e"
            "93aa84bdf4a0b23e37fa0f3e8cbe643ea90443be0db7273dc0925dbdc7a72e3dd76c04beb1ebe53e7b19683d006f35be56c1743d616fd33e"
            "db09babd5a7bfe3e1ad34cbda3dd12bd66abb93d6cd6fbbdae8d9fbe7cfc0fbe39b270be6e0a433e5c6aea3ce24c8cbe1242f13cf6ade5be"
            "77d5493e6f24853ce217883e2200bb3d7407503dfc014d3e9314533d794e393e276b2ebe7d9c8ebd2030ab3d2f91833e967e84bd783e64bc"
            "ae3ab43ec3309a3dc162913dbd06d03df2b2393d73d19ebc2a48d73c740cc7bc6c232c3e27dffe3db7d123bc1d0e433d5fe1dabd763c18bc"
            "cd1094bdb50c8dba3b54163d060c33bd4470c83d5733833d379531be58e944bdf7f40a3ebfca9f3e8f2dcfbdd7470f3ecb349b3d7a16ec3c"
            "0d088cbdba4939be5ea1023e5e8b273d1d13b53d068e2fbea9119dbd304b763e0711393d491b643e37dd90bcac26bfbea480bebceb3da23e"
            "3f800bbf09a7cb3eb45e86be79f7853cb25af13db8331cbdab06efbcf0e7babebe5590bec40cae3ecdeda63e1ef7a0bd117197bd32eb1c3e"
            "e018adbe6f25873e95e5e13e265afe3d52566b3ea634aebdf218aa3dc553133d7d9fa23d5d7b01be33b475bdc462fb3dff8e093ec967d4bd"
            "06902dbdaa78273dba1287bd9aa092bd098f60bcc57d23bc393fbe3df6b25d3d72818d3df1edd9bc28072ebe5307863dea670e3daf9bd3bd"
            "2ab6aebb20f36cbd6b77f53d71243f3da56962bda421d4bd9c21983da4be02be4ce740bdd352203ef46dbebd51a89abd807cb4be451a07be"
            "ae671b3ea2a18abc3f64e73d07e880bea42bb43dea9d2bbedf6d4b3e3b779cbd9b0e0e3ebe7f0a3edd8044be880d433e129bfbbd9cd51fbb"
            "1fbb1cbe3f7dbdbdd94f8cbdf08f0b3ef6c1fd3ef6addc3e4bdc9bbdabbdccbec38af8bb4190ebbcc6bf99bd64e583be5d24173ec51ccebe"
            "a965243ea65aee3e7dacbfbe4ba9443e26c6903eba2aa63e5eb5c73e96ddbcbd2cd5193f8d0c8dbe0253c5be831d1c3e8b4da6bee5c6c8be"
            "6115b4be9ba3243d1b40b2bec836a03e3ec8e7be22f90abe94db47bec480e0be03890a3e4a339fbe7686ec3c4b047abe112f25bed084ed3d"
            "cd564bbeef21ad3e6171683cf754c3bb13390dbe5a53833ef04319be868a3dbf0467203df6ab39be9b2d82bb051cde3cd2e25ebf2af6593e"
            "95ef363dd1b1f9be04f4973ed0679abf40d4e3bda07c99bf10e1263ee9bb6cbfd4a1dfbe0945d53e8b9cb2bdef0b9a3e9563863e4f1aa03d"
            "79623cbe3b17e13ef652a1bc4eec85bf3d0c323e05cf7b3e85f2713d9013053e1c1028be0f3f76beeb27f03ddbe575becd90e2bdc3aa69be"
            "cb0a813d09a5bb3c5b52c5be9065383dc5a781bd41a890be1e70d53d2b307b3e0567bcbe3af88bbd263aa63e738c32be78593dbd7b28603e"
            "42eff5bc10f7bbbce32e9c3d0d4a2bbea41e063e9163333e0ad879beed04903db8ec52be35f48d3dbdbd78bd2e43053e3797183ed4f8583c"
            "694f10bd9d4d753eae8b54bd4e9a183ddb34a7bc587c5d3c8bccd53d63610d3e9e7a0fbc9b84303e5d92873e4057543cb425193b0c4cb0be"
            "2719e03e19409a3e0968f3be2b0d6a3e5c5671bf21c11a3f4cd8bebed546b8bc26f5733f4447df3e82a9903e6b4fe63e51ab06bee35e9bbe"
            "9b82053e66be79bed664f53c7dfb083e9ec0a83eac6fe03d2242593e102d293e18af5ebd8bf62cbea856bc3d048ae8bdf38ba7bd09d3e1bd"
            "9fb7ccbd5817cb3c8a40153e6fc880bc7b19e4bdd862d93c555b77bc3fa6a6be066ee33dc5cb003d55520fbeacf8d8bd70f7cfbdffa9f4bd"
            "8cd87a3c2d0b30bd48c4123eb630933e4441c23d5a62d2bd47c2f93cfebe34be5bbff43e418b22bd3bd2943d072a083d3beeefbdb05c0abd"
            "a6185abeeaa4d63d29e605bd69f090bd51df843e95fdb73eb7ed3cbfc78243bfe7ee9d3e6358213db0835a3e9abdcbbce7fedcbe4b392fbe"
            "74f05fbe45c4f63ef22a02bfa0e33dbed014e1befe2bf5bd74a13dbc286ff3bce404dd3d5c948ebdaae15cbe3ddfcbbd8246cabc8fe226be"
            "ff2178be9812a4bde515763dcd87463eca4cd73d7b8c36beac9504bee894163edb8f173ec979ecbd614e1b3e7eb0d1bea63ac6bebbb2fd3b"
            "53e1ddbefeee22bf1824523ebba842be0e06703cff4ba23d3abd973eace3a53dd1c631bce7ff773ec2a80abfa01d4fbcd5b0023fe8a4983e"
            "6c0dc4be819821beb44310be3c70cdbedaceb83e71dd063e9d72723e5304b8bdd8ccafbe4259ee3d902aa3be72d759bce9d7edbc540c92be"
            "fd0eac3dfc70203e53836cbd59ed41be2876853df2ba23becae0cb3de9d7d33da1aff5bd048635bd784a0fbdc1e29e3e6fc59fbe1f67d6be"
            "ca8238bc52ea32bedc6233bee9aa7dbd98bcadbdbd534fbe19ccbc3d982b7dbddf1229bd8334b0be6cb425bd045a18bfcffd343cd0b023bf"
            "966dd73d3b6037bd1420bb3dddb01fbd4aae0fbd7d87acbdec26d6bed9d83cbdfbb7913e5c1deabd2355af3db278583d712f2ebc7364c33e"
            "80d4abbe5d07d8bc55466bbe9110403ec9e8853d3ba3d0be7a37cfbc77f99bbdaf5b1ebdebabd63d7a6e583d0430e33c099b343da029ef3d"
            "49a9a83daa28e8bd5812e73c9d4865bdb8788fbd9a3b87be680fa5bd96e2733e3c167c3d54b7be3cfcc6413e3631b3be557b1e3ea514debd"
            "5e9b973e5bf8dc3d0c9559bde6afe7be80a8973e5d3d37bea3e678be9054bcbe69cca33e12ce80be3add02be993dafbdcf7f823dee5f04be"
            "0bef843e892ad73dab09a43dc9d705bd444777bebb7349be879875be380047be4c51ecbdbd506f3df6422ebe06ceecbd54f095be1c2afdbd"
            "256d543d3a3a1abb4ad6a1bead23213e391f573e5fda9fbd5a536f3c0f801d3c4863bdbda65b00bec510833ef29855befd9fb13be505b03e"
            "f8b4373e612dfa3d4841903da635edbe7d551b3f347fa23e34ef9b3d783b8bbe601211be96c64bbe39a51ebe951b823cd28379be2762303e"
            "39eaab3e4ab020be3a407abe8ffaa53e1a3a0e3cef3437bd7b6e62bef9e3b53ed7658d3da6e4053dd8e3093e69820c3dcab67a3da82bd23d"
            "aa00913edfbb21be024a3abef5de42bd918def3e2815f53cf6d2ae3d49926dbe4d28053f6008753e2536cebe27f09fbddc64843e39f51ebe"
            "265430bc48df7bbe4e2fb23e3cbe593decc13dbe96b07abe83505e3e9487cdbd42149fbd6fad99bca4f934bea0e418bd9c2e1bbe7d91103e"
            "ffb010bd5fc6cf3ddfb60d3ead3311be32adc5beed395cbc35aa83bd07a2233e3751653eea7c9ebcdaa3b7be45ee46be6fdc78beb1ee3bbd"
            "52da203efac663bdb2566b3d3dbdafbddbb5083e42139d3d457d14be7cf3413d453778bdee071cbd05d8c9bd368d0e3e7e2c533e10575c3d"
            "e0cd1ebe0a41a93d67c9073e22fa653cd659173efce34c3e0f5bc23db5b4e83d8958ecbddc6c8f3de959ca3cda52293db65a293e7478cbbe"
            "718a27be7561053cb7dddbbd713c72bd5c8ee2bd17ee613d2ddb78bbaff8b3be2996b13d1ad20c3e715bbbbcdb3409bdfd96c7be2e6045bb"
            "3c5d86baac11483dff81033ea3f721bedd2a273dbf14d3bdca0cb9bd593294beffe4023e65a62abc49418a3e7662823ed6e11dbebddef8bd"
            "867a93bc055988bd3a02ce3da61e32bc24425e3e8c9a46bee3d7fa3c13dc6f3effd873bddfe67f3e702d55bbec04bc3e3a7768bdddeca8bd"
            "a77ca23d693188be19136fbda97efa3d5708473eee74293ec26682be2c1f253d9fbbb93e8c28003ebd250dbd7bcc263e9de41a3d9d87fb3d"
            "0d6a243d192a5bbef318ad3e9f47353ef204a3bc2d76d8be28a8b93c804a5cbda1cc003fc3524bbb30a6693eeab6bd3e583ad9bddb61063e"
            "f8be0cbdea94b5be86da26bccc2eab3ddc41e3bd9e4edabc4d6c02bd87d5ffbd331a29bdfe59263df5030dbeb181103ef293a9bd4ca5a4bd"
            "e70d94beea79013eace932bd25ed973e52c1c43c88b2133d5b09503ea85edabe063f863d4b5495bdc56420bc8e88fabbd91505bfa449923e"
            "79ecd9be8302b43d2f9479bd90a1eabee147953e286582bdc3b23e3dd5f482beadd053beb7d49e3b9d34963d89fb253e4b8925be86c5033d"
            "6c4984bd9b17803db042c33e8df2abbe2b5f5fbeb94060be082b983dea34293e77d71a3cdbbfbc3c710f103e8579e9bd3213653d6f2bbebd"
            "8265f7bdd055683e12e140bdc044ed3c55af88be439653bee8e048bed3c0843d4c8e253e15d9943d990b8cbe2c8806be27bc33bddb47a03c"
            "12bf9a3edf29aabdabefa63c4484293e"
        ),
        "<f4",
    ).reshape((34, 24)),
    np.frombuffer(
        bytes.fromhex(
            "a97b1abeb4b53abef9e491bcae1f443d9843e13d947f563ed01f2d3d559eab3d59188bbe850e283d285b4d3eb3d6e6be2610d83d47fd8a3e"
            "d50106bfd140dfbe971f823e6f80333ee02fc43d5359c0bde2f3cdbe1a3b91be3156773dca3fb7bc"
        ),
        "<f4",
    ).reshape((24,)),
    np.frombuffer(
        bytes.fromhex(
            "6d227dbee1a151be95a1dc3ce4df52be297fb03d9d6d98bce878b6bd952e9ebd76d38cbd973da53d92a7d13d174a0d3df8ec16bf68479a3c"
            "65a2663c41fa82bcaa86403e0430003eeb8fa6bd40c4e63d31c8e5bda60b07be9823a33e83bc9abcd51e00be191de9bd569fa3bb88ebab3c"
            "6a581c3efe5f723db35ad9bce2ce403d8ac16e3df2d0773edfc64dbec4f2f4bdb90f80bd00a72fbeb38b9bbc084edfbdcb88d4bc3054ce3d"
            "cf49a23d0fe03ebc5a6601bf4e9f6d3d02dd303d4e799c3d809f14bdf2a2a73d690d0abe6e139abd3edbd93d817e61bc29e906bef64a99be"
            "b247223dc98abfbd7d8533bee3fb2bbe35957dbe31c6823e15d0473cf82bbfbe9c13cebddf2ab2befcf173bd2993d03d5ad731bd5418303d"
            "13335ebd33c74dbfb8a1eabecfbfdfbd201a66bc447fec3cd0021e3ed8502d3d7627643d1d1fe1be135336bef10af03b2ec603bd4650bebe"
            "9022913cef2c8d3ec75e54be4024d0be749714bec1ee21be163d39be7f0c17bd458333be2fa17ebe9248d7be22e7013e0c8ed7bd8cddf6be"
            "d073863ee63ca4be79393dbeae9a98bcb96e12becaf43f3ef3a811be504da93d7354c93eea412a3b3f12483ebc11f13c1a991bbe3a468f3e"
            "98be7dbe45362a3d646f99bdf4122fbe00e84f3a8568b43dc45df3bdfd62a8bd9f71ae3d18e105be051710bd38cc0ebec2017c3c691e8ebe"
            "09f334bd01cbe2bec42cc33d1893fa3ea60854be71fd8abd4df9743d8697cdbdf305f8be9409163ee875a0bea613ea3ec6cdc9bc759f0bbf"
            "a0d7debd9224eb3d17f49fbe75b7923e30461e3d034a013d489acc3db1b0863dd64908be2b78923de315483d2cb9763d9f94193d2cb01d3d"
            "74f6f6bd12e1e7bd0ac71dbfbcd6a53d948033be98d8b4bc80eb23bed13a0e3d2dd5c13cca58093eaa5b05bea9a931bdbce9723d25c100bf"
            "125cbebedc2e0ebf003887bd7bf98abeb7f6763d5a62fb3d3eb7a1be6b141fbdad9099be13733e3c70ff3abece5967bd5b58b43cb4bc10be"
            "d0acedbd1e54a4bdb5ba1f3d7502a2bd5f48bbbd71fa9dbdac5d3e3e0b24d5bcf24a66bd1892923e00f25f3e497324bd002e48beb697fd3d"
            "c9d55ebd4d31fcbdbfff12be9cc6b83d2d5bc83d0a06003e71f00cbd4ba2fc3de4abbebe19929e3d21507d3dc4a0353b0d418ebdc9e6513e"
            "b47df9bd7e5cc3bc96e4063efcbe203e24393abe5873c0396d2926be44cdadbee69f3cbe062ff2bc773786bd0d4e2dbec86b0c3e61a016bd"
            "d180e2bdc3be003dcdf015bdab37c3be64458b3e6abd223d4fb6253d50b31cbeecc4263d68e0dcbe246431bef0024dbd415fc3bdc9e83ab9"
            "84af7abe89646cbe90b4b83d563a81bc64ddf93eb77b30bdf1b6b03eddf407be541686bd46ee3a3dfb654ebd1d10b33dba43ecbc92611c3e"
            "e77572bd8f918b3e42293c3e705539bdead2743d202a073eddb6bbbcee91b03e3e6d423ef66ee03e764679bdc520b6bdb0ae7a3dcdd785be"
            "3452c2ba9175993cf69a0bbe1a9b53beb0732e3c6fab8cbe0194913d52d86bbe55b00b3d17ea8ebd66dbb6bdd8154dbe420118be6e7c8d3e"
            "231298bc7be355bf1c94bf3de5c16d3dacd5ae3dca0599bdaa202cbd7c96adbedc36d4bd96a3e0bd59ba07be0c32e4bd5e3ca7be99fed23d"
            "4be7653d0e3d533e86d7aa3db425283ef72422beb4439cbdbf5c0d3f6bccb9bb483c873e7c6b82bd4fc41ebefcbca9be4cc603bd7b77143d"
            "3c2dec3d1a5888beb403c53c927921bd891bd9bd40a90f3ef220a23d05bcc8bd02b532bd6343b3bd68d249bc922db13db96596be23fbb73d"
            "875a05beefbe6c3e406be53c8ddc39be9b81eebd7f969a3c6d86aebd3a8c88be58b58d3d047622be9edea1beea9639be4345603d66196a3d"
            "ce49913c519c00bd6447533e1bb1713d81ce9d3e3f1aa5bd4dcc92bee3b9063e2e7f8bbd47d601bde327cabdad0a4d3d2d90103e7b20f6bd"
            "a88d093e0984a63db9ba773e65eaa1bdaaae2cbd78584fbc43bbb33de8f3f13d557a843e3344033eacd78a3ec344173e36e532be739f5e3e"
            "3e0f4ebe857184be5edbbe3d2a2d35bdf424c33d1e51f53cf94e27be15f844be98984b3e7d858dbe7a38403e6a2eeb3dedaccc3ca06da13d"
            "138630bd357187bdbaf178bd170fb33d5fca86beb76470be6c8cc1bd6eec6abd5353eebd3c08293d1ccb453e9188aebd1f01c5be4d2920bf"
            "13ebe93d0c8099bd37f81abd7c6dd3bd2dfdcdbd1260613ed147c9be1d62bbbdc98352be71e33bbe6f5881bd54d1823eda4182bd9012843d"
            "f501973da5300fbf61b7e4be0573a1bc8a52c03d8da88e3bc97159bea68d093e0bd26a3d5c2bd4bed11320be3bbc193e344b75bb0fda28bc"
            "2df950bdd18e653e47bdd4be9eb385bd7f76cc3c3611ab3d99b5463ee55a81bc299d09beac73e139f75e37bfc1c2b6bed54f66bdeefb16be"
            "fdc54e3e534b36bdc8fc4cbde97a873ca1a1ebbd3a2d13bd17ab60bec2ca5dbea18ce13d6585d4bd157306be40ef50bea29aadbebc5085be"
            "11bf543ee1e3e83d2dafc7bc1b85993df17acd3d7fcba23e19302bbd5b942b3e6921113ed896eebe6c3a8ebcfad7be3ea7fbef3cb6823fbd"
            "e65153bd58fb42bd4ca0623dc55d14be8107ad3d82e31f3ea625553dce15343ea1adcfbeb405183ef1a70e3dd3adfdbef3e7443e0679ccbd"
            "370c5a3e1e8087bd07581abe4beea9bd9ba034be87c187bcc2fa7e3df8449ebdf4650e3e06060ebe1d46be3b5ae4a5bd5a217fbc4e5d0ebd"
            "eefb7e3d14e447bdf7861bbea766b1be236f3cbf8fb5e33d27dea0becd76b2bd336b71bd2930ccbd0df8583de482e33db6c802be6f20673d"
            "3328debd4251d13c6770083d682119be0d1c87bd22e72d3d69cfa0beabc9543e8907173e291fa1bdd90c323e3f22b5bd1c0f8ebd67a7423e"
            "a8cb393d32598cbbfe1708beea6b1dbed40591bda82954bd44f195bd987f69be7f9cac3de21a5f3db05f6ebd4fd4ec3de49dc3be761158bd"
            "fd0548bdb634f1ba15b9eabd0a04a5be56f9523ded9cbbbd39258e3dd7e9d23d02e7fb3e73078b3de522d73c3a5cbdbdc77f843e91d1403e"
            "bee09a3db3c5dfbbadcc82be1feab8be502de4bda38282be830b23bf1a71773d60c45abda281343e6d9ef63ce8dc33bdb8c1ac3c7da58ebd"
            "15cde3bd0264e03c69c89f3e6bcd8b3ea0f638be15c8853e0eee973dda6951bc18b6f03d1399babdce2a063ed6e57ebc7f0561bfd12b623e"
            "2040fdbd3c9270bd3380ee3d963ba53d8e5fa3bee9d206bd1ef6423dc2d4803dc16c19bd9a31b83d17de123deb692bbcb21576bc085a8f3d"
            "678e76bf504da8bec1470fbe049c3ebe57be7bbe71b61f3de11be1bd350eefbcd93005bd914f0bbe92283b3d4ab733bee4b7dc3d4651e2be"
            "23b81ebd5b0e07beff5f6d3da4bfe03d15b6edbbad2bc83dec54dcbcbc5bdb3cf60928bedcbb59beecc2463bf40e103e4a02093ea0e4a9bd"
            "4eccd13db408b43dd30591bd4662013d99baa0bd3d43c1bd9f24163d12d2ac3dcde91ebdea1b88bd1079c1be3f67573c0723b9bd28c06dbd"
            "f5268e3eae20273db083fbbd8a33a73b3ade57bd9e30843c09a8c3be076cef3d68b73ebed3935bbeeee96f3d46ec143d22209cbdaa1f9cbd"
            "77c00abdba8f6bbe8426883d9f3a303ef61e913e6aab89beda031bbe9aabe4bc0c2f87bd20861abe96a2a4bd686120bdfdada2be0572ffbd"
            "28a67fbd83fcd5be6420623ca9fb48bd4c6347be6220dfbb3e37703d005d49bec6bb81bec23d2d3def50543eea1638bed4564f3ef2f193be"
            "f962463d1ae5813d8668b53e7f59b8bd0d6b173e9bc238bebd13cdbd1e1493be0e01bf3e29af2ebeff61c83dfb8e03bedc141c3fbd75c63e"
            "a52d9ebedef612bec00ba4be6f55bcbe5f18ebbd1b175d3dba78b83d446bcc3deb93833d3ba44dbe2d5721bef4388e3f75bd063d15b1d83c"
            "21045abe5d5c1e3e8412a23d1b5e2c3ea8264bbeda3d64be99a2bd3d4e147e3eb587113e7c881d3cd7c93abeaf8ca0beabeb8d3ded37dfbe"
            "0d95e33e4361483e7f0c0cbef323ba3d6971853e9e0a1abc22a3e73dc3e9e73d8d023dbffe72333d5dc195bedd3f8cbc136058bdc8a950bd"
            "b4a7163e4fbc343e05fcb8be06e6d6bc95e580bf0f56703e676200be715175be7456bcbe16c60abef2ea1bbed95a223d927ac8bcdce0d8be"
            "022ad9be98d29abf9c7057bf622525bfc569d03b9f6231be0119f8bb77ced43dd625dfbd4043b23d49ea64be154fdfbc5304fd3d034f563d"
            "320ebd3d3baa6d3e34c842bdd14996be7d3093bda115323e1a89be3d8c28123d4c69bfbe767d29bec794423c931077bdb3aca2becb8617be"
            "785f44bced46c7be10bd7c3d4e98c7be659bfebde51cdf3d0e9689bd293093bde3fa4abe31b1573e3244a7bc71968d3e7d098ebeff9bbdbe"
            "a2f12b3e1554273ec8a39abe4e75afbc624c163e1ff43d3e29fcb9bd78d9d23e4356a23e79a9543ddeb444bd612d12bed433a4be1f8e80bd"
            "ffd33e3b8cdf94be6f22d6be7be09f3d578756be3439a6bd970c5c3d6ba208be84b35dbd0c83cc3d695287be61d40abffff2e9bd438911bd"
            "c1e8e13c7bcd15be1820afbea6c18bbe1b2bb03c013504bdac8fe3bd2aaf873c86966b3d4619983b411b08befcfa69be3a00843ac8d775be"
            "642d283cd9c2253d0ee356be7cde383d26b43f3c4838bebe291033beb7808fbe43a8b83d3aa9423e2ddd353e9b898a3e5451cd3c061546bc"
            "946c0f3e0c5704bf5fe0a5bc60318f3daee9d83d9312eb3d93b8703cedf3dcbe761b80be69a3e6bccaa5b23b8c1129becf16c5bddf514d3e"
            "995aa1bd5bd98bbe23877b3ea9aac8bc9a414aba8cc3d03c9e4cb63c271a923e00df3fbe4e1a05be977ef0bd5befd9bcfc5b093e1b8c56bd"
            "2f8b0cbc2e04b23d11c177bdefc90f3e5b96143d263a98bd94ed853ccf06b9bd816ea5bd1f3eb5b8e34649bd131cd8bdb7a2063e87ed4abe"
            "460765bd04bca6bd3cbc59be7c8b063ea878a3bdf017b83df34599ba4fe2fd3d3abba93dae3702bda1bd133eb5d4b43e1dc413bd86328fbe"
            "ca2c483e084dcb3bedc1a0bd2b1b8e3da39e28bdb7fe373d9ad20cbe349f60bb0134dabd10f18abd232a6bbe439798bda74360beb6f51b3e"
            "92ce29be138706be64639dbcf2ef31bce526443eb744a3bc3cfba3be44ff913ce0ab54be7d24483ec9ffd2be477c9ebdd501253e2c4d0c3d"
            "334a05be74beacbda10cd93c47a5833d401084be0014bebbd3e8c33d697b4abd0192513e367c163e60183cbe7783b43da6032d3eb23b8f3d"
            "de4166bed0e8f0bc7537bfbc751fcb3cbd865e3dc9be07bd316602be4ff9783e68a24abe63e668be3a197cbd8ccd5fbc2bd72bbe3975a43d"
            "5462aabc898984be449834be571a42be848d893e70eda3bdd2be273d6a6a98bdf87287beee58bb3c96f99dbe3f2226bdb150d83bcd1d5bbd"
            "8d7d5abecfe8fdbd6188ed3d78583bbd9c6fcfbdbe2affbd935792be3525603da37c1abc78dbe5bea4c81ebd3898b2be63651c3a616569bc"
            "5eebf4bd4da20cbe9a4e3abee969aebe29803bbe1eb586be3858cbbd86c21abe27c8b63c3cc3aebd66ec2abe9b72a3be9d21fbbd1f7488bc"
            "de2ace3bd4d9dabd489b16bc3a7c223e68260e3e6c7899be00b76f3d919e273ef07111be5df81cbd96fcf33b34e8e83d31d14fbeec3e823d"
            "c42bfb3d1c09bd3e90cfcfbdffad44bd3f82b5bd66c5c83c3bad74be4812c23817251c3d79dd603c15420cbe4f2213bec594d6bc47805a3e"
            "a36067be289a81bec5237cbe34cbe8bc4945c6bd7324f2bdd4fe9c3b21b0253ea0a82dbea9131ebdb638e0bd2b7e0d3f7f3816bd4b0bd7bd"
            "181484bed0a0293db0f8843e9b675c3d23deb33dbb3f95bdc4944c3d74c4a53e2caac53c10d0183d820eb13d1436e4bdc8f28abe380e303e"
            "241046bdd5b1163d3ae6cfbcff1a793c14feb03d382a403dbb64bebdedb61c3e6bbd83be0023b1bc800c5fbdf7af12bef53bc7bd902fb9bc"
            "52d4b93d63a917bdd37b06bed185babc3bec10bfa5d60ebdd0b86bbd58fb7fbed3929fbe6b6e67bec4578f3c42e5943d853a913df98012be"
            "2d4294bef31f0dbfa443ccbeb17becbe5a3aadbc9343ccbdc7988dbd29211e3eae44d5bc14b20abe2c3453be636909beb5bdcebcb9a35abe"
            "b0f1f33b885f903ecf3e433d09e619bf99742c3e591358bedd5c02be34452abead0f2e3edb60d43dab1141bd86cc0dbd90ea09beab23bcba"
            "716210befedc25bee25548bee926233ea1dcd6ba12b3be3c06e780bd60432b3e988c62be21f83abb28b288beb795523d6f3bda3b337827bd"
            "b551c1be81b4463e07e871be3ca769bd3b56983dcced093efb1d48bc76d98a3d191187bdcb451ebffa4dae3c5cdf02bd851ea6bda9890e3d"
            "976a643e2ecbbb3d4c44febbd3d9a2bdec189ebd435216be5691133e18b7debcb3819ebd71da2dbe8c3e553db76dff3d6bdad9bdf48ff33d"
            "526e55beb9f525be453160bd7ec49c3c1bafe0be81c6f1be769ccd3e58ef683d489e65be3a8d63bda7af21bce7642c3da76b09be81b1bbbc"
            "85ec243e9b424f3d2c2ed8be04c339be49c1053e2757663edc57823e40fbba3d25a123be98ec29beb635ae3c5764263ec1d1903e2fed953e"
            "44d5733ef485dfbcef284bbe58a4b83cae542a3ee7ef593e6e80e6bc01ec3ebd79a035bea5e69d3e1cf972be1b30d53ce5221c3e6166fbbd"
            "583a80bd3821043e2899573e8a6ea6bdcfed0b3ed9cfb5be9b5ad7bb51e9fc3d911aea3dcb43a43e4d8122bc427c163eede010bf08936fbc"
            "2ac91ebefaa4ab3d610b13be609035bec5c4e83dd1885abefdaaa9bdd5fa2fbea17aa0beb812f13d553f3c3ee753f1beb8872dbebf6012bf"
            "371e38be2096903ed4b9b73c544a9fbe450d173c69e7f6be035369bee571cbbe5894cfbd66198d3d89f1dcbd0d21a13d52f54e3dbf3e15bf"
            "682f783dc3ecc23d310d8ebd4d4264be5145d9bb3dbdf1bd8386e9be28e188be120adcbe25487abdce94093dc72e8ebd086cedbe55ecb3be"
            "c637bfbef548acbd3dd4603e09198ebe07821d3d45c8efbcaca725be6e1fc7bd4d6addbec29f9b3ebfbfb7bd1d7e3f3edb5b403c680c123e"
            "511a2cbef0a76ebe27c661be293b96bec4a7b0bd8380833daa420e3e30b536be8ee3293ddd4b6e3ee73000bdeaf7313dd5c7803d7bf58abe"
            "9a845a3cd99598bd0414d2bee6a1d3bea825d3be91a01abf7dfd3ebeb161523eb8ecbe3cd08cdebe6823213ed06358bdcc8847bfa2b25fbd"
            "83515cbe0786d53ea11d98bef86cb5be24c652bc379965bc560757bebf15f73dc32c4d3de24665be241e283e6bb80e3e785ec1be1efe9abc"
            "420e3e3cbc42363e1e57c23dbb12983d93b029bedb812fbeb72a97be2aebc63d8a9eb5bebf5bfcbc46b7fb3b5f93fdbde6b7083ee9d2f33d"
            "58232bbcb48b8abe955ee5bda47094bde02f08bd131887beb5c196bcbb4ac6be10a90d3e15a6cb3d2d6fe3be48ca00be2b1703be0529453c"
            "bd2db33b4768a93d2233333d3e371ebe82d394bebc17c43d1fc407be10b5313edf44623e9e2348beeab01b3e2555e13c53595e3ef3b6113e"
            "b02cbb3d2910403ef14990be2716bb3d8c7ea13da66f9abe17955ebe81de293eb3ccce3d063a2c3ed1002abd26bcf63ddb66e1beb9fa9fbe"
            "43261f3e1d0d013e1d0cf93d980a823e714beabe24a2e33cf67b553e3ce2723ead016cbef01a4c3b721434be4e70d4be6ef217bd3089f83d"
            "33298bbe9f202dbe7ec84c3e13d5853d09db54bd86d3e83da4ac82be768bd1bec0cf943e37b1a33d2a2a893e76b167bda4c246bd1a4c05be"
            "482065bef7ba0abe58ed52bd5cd5a1bd42385fbe19b287bedda1703e0986ddbd23899c3eba84693e9f0aa4bd64ac84bd0c23a13d2bea413e"
            "104f87bd283d2abd2a3f6c3d03faa33e9994163eca2e5c3e33f886beed1d753ee7db1e3dcd14903ed46524bb6565413e490d1b3e84de6e3e"
            "6b725fbee7846dbe621e083ec68489bd57005bbecaa68e3e5e9982beed0990bee86b533e7b0e8ebd0afa883e80a4523ec093473d461720be"
            "ac285c3e04db64be78534dbe1568bb3e2bcd923dd5f491befbf3103e567f52be2ea5a8bd6f9cf0bcbe07a43da2d7203e092900bf79de94bd"
            "e10832be068ef33a416395be143db6bd2d55ae3e9dda7e3ecf04083e4ed4b63dd7dcfbbd934cbbbd0c4d403ee89b833dd727ae3ec8418fbe"
            "db3b42be6d6be13d29c6c0bcc2ed52bde99ec43d4de90cbe59ad613d555279bdc8ee743d669e41beb86d36be4df93abe1a2bb33c374f0cbd"
            "a886ce3d332da23ef6d2bfbb1cca063e40adf1bee585e53dbaa735bc45d7ecbd2d8abdbcbef8183d32e002bdf77c80be598fe5bd6536d4be"
            "dab86a3c391614bcfd19203e50bebe3d927ce63d230520be535a863e7f1810bdac89603e88070fbeb2ecfabdf550fc3d39d81d3e790eae3d"
            "e01049be518c383d1d90c43d935a0cbd3a2288be8775e4bb0a25293eb912c5bbf4c1263ecce05a3de1e138bd6311a4bce8c0a33d90895bbd"
            "4b68233eda5455bd123f1cbdc704413e624979be6a25bdbeb5ca02be8e0fef3d2d9e8c3ed7dd92be1e103ebee595babd562e0b3e0e5d26bd"
            "260800be76bd2d3e9a4b523c87e1773ee15d3abe679e29bea5cfadbe3d0faabc7518bc3dc4c8a73dc2ab68bd1fc0b73dcad38dbd5b6ab43d"
            "c4141e3e40f3ab3db70a0cbfdfbf24bffdd0963d55cbfa3c5613fcbde98212bd78cc9a3df2f7173e55aa13be78739b3ed6228ebe01905a3e"
            "694edcbc508dce3e9d663ebdbaf7753e0b9208be2623c8bdf9aac8bdd4110c3e0c8bc13d9ae3cabdf46b50bf73331e3e3f86443dea4932bf"
            "e203bfbdf9ad533e4476cbbcb98e46bdfbaabf3d82e92ebe0fe2bdbec7ae523d0ed9523d4ea8273c94d7c53ec8718f3d98dcb3be37db95be"
            "fbc70cbfe379cfbe95d4b53d5650d93d227a033dc60243bebee38bbe9ce1613dd079a3beb3554ebce44114beda3e70bef2462ebe18889abd"
            "aaa91b3d7f9c64bd36995cbfa9107f3e5e692c3db451223ed84f233e250e323d95a45fbe00e1043e78d75e3d14477d3dd73d693d13a14ebd"
            "b7701dbba8fc653ebfbb15be576417be29c68fbe7d307abe1832b73d3146253e76cb263dc44a5e3e47c0f5bdee92013e4769ebbd4358833e"
            "992c013e8f7b74bdee66c8bbfbbdb7beeb86ab3c87d811bc6165aabdfe5b013ecbe88a3d52479dbd392da43e6270e0bece8dae3ed4df20bd"
            "d52039bcf25541bd5cb4fe3d2e76223ea1d500bd50b5303ec93b6dbe01a882be7cb332bf0a61f73d24e451be92a4d13deab1db3d6a9ecbbe"
            "176c60bcb2201c3e5d45b6bd5907f2bc6854bc3cf85f90bd88eb4ebe593b92be2a1b1abd5a087abec641c3be3b99073e99646d3d5bad353e"
            "d1cc7f3ee8e51dbdddbc853e6d94713ecaae86beaebacb3d1323903d25332f3e747cdfbdae1eeabb90e882bcb5e369be38b7ee3db912183d"
            "2e6e8e3d141c8a3e80d233beeda91bbcd99f983ddcc321bed70085be885525be78993abbcc8894bc04dcbd3dbbdd203d73398b3ec83e06be"
            "b1f8323ef7e800bb4a5c903e01c3733ec13fe3bd870f233deed0783a49ea823ac6a8f4bd0e7a973dda256ebea34b11bd1d729e3b2b5e033e"
            "6fcf2fbe15d9853d95132d3ddd677abe4c46e6be6fab9e3b739ae13e423c943ece88dcbdc30b863dc37b3a3dca9ed6bd44c4c43ef1b77bbe"
            "e6224b3d9a88473e73addebee7d5953ecbefb5bc98d8ddbedd8db8be04d1d53d1611033e0d2ac8beaf052e3ec9873e3e0c17853d4319c93c"
            "b867febc79258cbcec9340bdbde818bb7faccdbe7b4993bec17187be90288cbd622673be011c87bdf89454be71e036be16d1933d870313bd"
            "b2ee993c9f4648bd5719e23dec765ebeb3cb82bec949ec3df13f603de325893dcf02033e94a1e73dd5fbd83b5e4533befc3a2ebd938196bd"
            "f43aa13c9794e5bcc774b73d6ac657be40ed3b3e02fdbf3d4f52353c99fcc9bd6be4d93d7f4532bef68b353e930f403e03a0ee3cf60c163d"
            "03e765bcee90443df3d436be280523be0d455e3ecc3aba3d7c0a13bc7b4a0f3c332510becdcf3a3d4498b8bd4ab3743ead4180bec37f8cbe"
            "7bcb803df4fc413d010325bed577653e0b42c9bdec4f53be3931423b5b54573e4e16183e71e314be747462be917dadbddd18463dadfccfbd"
            "05ddb3bdaea886be8ddb96be9e4679be22ea0dbe921c6e3d6c49aebddc6707bed8b054bef2d8b43dc6da1f3e89aed3bde734ccbe9698bebc"
            "c494ab3d8a9022be69121c3e92d00fbf8b7faa3ecefdf4bd45665dbe44b7933e81cb38bee97b36be3226aebdccd4b2bebe78623e0e26893e"
            "80a1563e7966a6bc369c223f3d96a7bd90c5903e1c49473d6541debeb38d73be6b48dbbe0dcb89bc232a583e2430af3de8750fbe5960a9bd"
            "c2e86bbe9000613f9a439a3edafd023e8e7ff0be085d07bdf83cb23e9325083d0a13bdbcd0cba6be4576bb3eeb740a3e8494ae3e791cfbbd"
            "cf306abda42a61bea27e4cbebb570fbd63a2923e439287be499cdfbee44b7f3ea6eff83d183917be9a179f3d4ad16d3eb58160be5597173d"
            "41c281be886d3d3dbbbc513d6165adbbadfb573cbcd06d3dd49c41be46ec353d04001bbd93ad753e67b6d23dea7a033db4d15bbe0808c2be"
            "e8ed79bd85acc33ef9f95a3eac621ebe1250853d5af6edbe80a992bd97d05ebe161f6bbdd43ed13d3dc7cebd3b52c83dd11d16bedd97563e"
            "e38637be65baa3beae14933d75df8b3eb253f73d7c6c27be0318f73d0897e0bec99649bd468fc4bec0fa203eb8b3633ecc8b83bec7e007bd"
            "ff492d3ec2be65beddafbebd9fe1a8be24ff133d8c188dbe8b21593efa8befbeb2356bbdcf37a4bdf858653d00984b3e1457fcbe021e513d"
            "df1b4dbeb40d073d4bee8ebeee954ebe89f7aebceee7703d6ec793bea877183e7155953d1b0c983d0cd813bed7b5f93ccf93e33d1d3baabd"
            "2f92ecbd125fc7bd1f9695bd6d9f2d3e51c0233ed6a972be4785dcbef8c5c5bd86f28bbe3cbb0fbe42637cbd25001b3d9873a73df24fe33d"
            "048109bbe5c4f1bc9ae775be3100a3be9a135c3d005d433e911232bee085e13d104a653d41d9483e471c80bd5a36fbbdeb4e673e0dad223c"
            "5ed946bd953794be076a763d7bc59bbe38f0a73d51d026bc26d473beda01c93bf3a4093dc25ee7bd59245abe780fe4be57bd0e3d05d5d93c"
            "7d3f723e833a7fbd45405abbb40d0c3cf3d24e3d5e6019bf4146f8bd455805bc13efc83cc4512c3e989283bd686804bfd363dabe68cc15bd"
            "eb5487bc4177be3d6efe103e4e742c3eeb39663d204a2fbe9fc65d3e2b8a19bdf337103ddd07033eca461ebb4dae863e4d18c0bc035177bd"
            "5193323d118dd0bd334b89be182b2cbc6c6ff23c41cc813e429278be4879233dc2f63e3d942f073e86f808beeb906bbd9976a5bec9e4723e"
            "2bc5adbecfd2f7beb000c6bd45ccb2be04fe90be6a40c03df41914be68636bbee097013c6f86a73db85966be751f863d34fdae3d214899bc"
            "8e90cfbc5246d23ee82a2dbe0e4027befcb03b3d91f58bbeea8cdebd6d8b7dbd3f0e00be3afb893e257e68bd0a8f50be41524bbefd53853d"
            "74c42e3ef6582c3d728002be6fab163d3189efbebe1fb9be1ad80cbe41b11e3e1fa5ef3ddd1f96bea8de80bee05c15be62ad76be881a1f3e"
            "588bfbbedd0622bea068263ebbb7033c451a92be6d9382bee006cdbd8c752a3e88ac98bee6cf473d8060a1be5bad34be3fb7db3c15f9343d"
            "2dcc75be9a65ccbd0b9e713ddb7eb0bee558133ee8db743cfd06febded5724be0a76103ee742cb3cf33aa5bd8fa6883e0f9289bd0d3bcdbd"
            "40b561bd42db3d3edc7a7bbdeaa6443db903303ece09753e583e8bbdc29ff63d319a783e87213c3c4edb5f3db9f6023ccf5c4cbfbe3a853e"
            "3196e7bee484b5bd4d879a3efa537fbea1414cbe83796ebe2ff1c83d02d549be0bd898bd607c053dbbcd3a3d2acaaebd19ade8bd988dfdbe"
            "ff79a5beb0d4ebbea941e63d050ab43cc845823dc1faf2bdea8e4cbe6b5bc5be2d4387be11de753bf8bdc63c3f6d6fbe5fa919be6d5dab3d"
            "be335cbefbaf14be15c368bd7ee108be8762293d0ce103be2ce7c93c1ba5533ef0226b3e03e787beda1ae0bd7a1e87bd502ee7bd020c47bd"
            "aa8dd1bea0901d3eb8d16dbe81ef1e3e8e26583e5442c63d43b191bdd6bf0f3e782a68be2b885bbd3cb9b03d0d5279be4594dfbd1ee91d3e"
            "534b70bd93f36bbe6e38053d48fb283e7b2d7fbeaa2644bec13dcb3c5bfbdabd2a83923d8a5c5c3e85b80a3d8fcb7e3e87ef483ebe5bdc3d"
            "c42e9dbb9b31e8bc5107633e84a018be60b6d7bdd4f2313e348db93ea0f7323b209ecf3dcb9a35bed349cabcc767a23eb3a0dbbd8a25d3be"
            "2c9db13e45708fbee850aa3d287002bde417f33da6f78d3dced782bcffebf33dcf898d3a6dcbeabeca0d05bdef60493ebd579bbe64d0e0bd"
            "1994cb3d273841bef4d736bd13c90f3dc3d0163e240191bd779e0a3de7127fbd4a6f84be70d846beba39cdbd6a4c03be13a3a2be92276bbe"
            "622ca5bb9256f9b9ac0f3a3e8ee44cbe47aa98bd1eb8e4bd0e0e30bea2e015bed01296bc9902cbbb47153fbd9566193e223f5fbc17a2bbbc"
            "d4778abeb7d7dabde071803c073753be7885d8bcdbaddbbd4e2e87bc8504acbeefd480bca725f1be7557e3bd98402ebe6bcfffbd3fa5713d"
            "90e484bcdb7bdc3d23d9cabea3b9b8bd22c42d3dd1a31ebe0bd8a8bcd382453ecdd6f7bd49072d3e2824c8bd9b09753d4282dcbea0b1d23d"
            "79409dbe97de38beb96c2d3d812fa33d4fd263be61fc443ea6d9a0be976f70bdbdd9023e81c2843e2d15c13c7fa7da3dc7ce0b3e235a5ebd"
            "62e4133e4e5b4bbc6f5137be01dc353e17409f3c4e449b3a7fa8993e7ebf723b93ad963cc8581ebe5a01423ed54d8ebdaf7c49bd389180be"
            "6338f23cb336e5bc96e8a63d400b563d319ea8bc128a2abe0ca3efbd9690b93c9f52c0be32dac8beffceec3eb77143bef27a9ebeddfade3d"
            "66f3333e48783fbd4c9ddbbe32df25bd9716383d249a25be6374ee3d41dc033e082f45bd598d8cbd14ae493ca910103ef52224bfd7e728be"
            "58516dbe4f36163eda22373e639264bd7ba6733e922a403d4d7f1cbe75faf53d0885d1bdbc134e3e7e67923e3532943d404e14bd70ab8f3e"
            "458a28be501a2f3e5a1511bea9ee093e1cc14bbc77a3993a14beed3e5869fb3c510df1bd58be10be509cae3e31deaf3e62f397bd0181a93e"
            "3eb9d7bdb330d83d72ddd7befa32af3e2774afbec934493eebe49ebcc77b06be2f39cdba74f5fdbdcc93943ed9f0b33d4b1584be47fe01bf"
            "cb1dab3ceed253bdab0180bdcb9bf4bef71c3cbe9e7bad3d8136113ec525b9be363440beb7090ebe355d83be29e625be3a33f0bd48598c3e"
            "72f280be2955e23c9554b23ebfd23dbf3c88c4bde44d243ed042ca3c9aaa1fbe00141b3e055021be488801bf25a93fbd2d8308bfccca423e"
            "a5ad3e3e77414fbe208302bfffece0be5726fdbeda9171becc085e3ec9d1893edc83393dba7fcebdcc6620befee09bbeaf4e9a3cbea1bd3e"
            "02d9cdbe293eb0bd5cd8103e760edb3c7cf3e0be947096beac2eb5bdcd1ac1be1382ddbdac959ebcf8260ebe8994023e9df7353dbd8c963d"
            "2c4e98bea0a6fdbdd68204bc9ba854beadbd5c3e325fb53e77bc5ebeca2d00bfc1ef62be298b01bf3879efbe8aa03d3df4244bbe015c86be"
            "bb76febd95b98dbe6898e6bef83fef3c4e1912becae77b3eed120ebf3c7072be3c73b43b121d023e8039a1be43ab20be992bc6bd6ce48cbe"
            "f3bdab3d8163633e2584ddbcd02fa3be3c84203d582152bcef975dbe7ad8483e10e5833dd57992bdd21af9bddf781b3d9223e1bde2b314be"
            "9253473eb8769ebd2135e13ebcb6d93d3385c03d445a59bd961179bc0b40373e2d0bb0bd88d36fbe113825beae2d04bfdf022d3e84c4583e"
            "b0ee0ebf290490be133eacbd66c2e33d6aac373e54b2683d1863f7bddefd3b3ee4bde8be93344b3ed9e0d7bd9fefac3d7eadf13d617abbbe"
            "d12b843d4838873ed09d463e0a1e093e7bd2f73da74c7e3d5e8a043d8c16eabd985ff23cd84818bfd4fa74be6a0bdf3cbca0153ec1f45e3e"
            "251ce5bde8d2383e909ef6be0cfa67bee687973dff84443e6c2af63d24b02c3e7d8b23bf83fdf73ce4f23b3ef30b843e01361bbe3e86923c"
            "4e0f6fbed1f41abed68d86be2bc8303e00fdb1becfc695be01debbbbc545983c09389c3d9f07563e39ec46bf6a9af13db53341bec1e3103e"
            "24cbaabe290d9e3da3dffa3b94aa8dbdd91599bda1ada03e32260f3d9fda973d113894bed20190bee78da4bd7b4ff6be9246a13e83e34e3e"
            "b4950bbe4534aebd192cfcbc983db6bb5ec20dbe43cc5abe96f7123ec26d7b3efab0173ebffd473cdc29f2be13ddcdbe085e4b3e4909b83e"
            "ab3e5b3efefa243be578d8bdb6c7a03e8de6da3be4ac99bec03ee23edefc5e3d7968d1bd9310843eb67a11bfac470bbde760b73d1ab4bdbe"
            "d5cc6d3eb8ce113ec3d3ed3c201a9abec65950bc388b203c49e11fbe44079b3ecbe8023e25d9243da91b3dbfe7ddf2be0c625f3e97fa873e"
            "460e5fbd26c9a43ec69e0dbf57158ebd0295c4bc33686bbd250bf8be8ebd173eac3bf93d13ec283d215272bea3bf843d8e461a3eab6e223d"
            "b26f4d3e6d0d243e61388e3da1545cbc3aa3e6bb1975553c5362693e1c8981bc7fe1a0bca1fd03bec513013e9eef073ebe0d11becd1895bd"
            "6978b33e21b4d7be4d07ca3eb01921bd73088e3e40a23a3e9293223e4cc5ff3a8c5d1fbee987a9bd19b956be3e8adb3ecf02c9bd395cf43d"
            "900b103e068d8abd1a94e7bdd4a8ffbe8f86053e409cdcbd3297863e8c78c8bd915cac3bc81174bd0b24c33dcf813ebe90f9083e236908be"
            "0cdd4dbeea5cb33e005bb53ee19e8a3c633ab8be70559d3d462b8cbd7013fc3de32a513e9cd9a83d2b903a3e9a7a3a3de393003e14ee823e"
            "2934c63c0f96a03c9700f93d2a4c62bdbf46503e92ca46beaa0580bd96ba323e33e05abebc5456bed1eb8abeab004c3d5600823e882f32be"
            "b43973bd49f1dd3b50f7063edeb9733d8e00fcbe3aa7a83c263be83d4bf8353ed92a3cbeb0aa34bee5ca39be65b008be3931893e1915343e"
            "b0e374be12a518be79cd39bd7251593ecb5bf1bd462a453e75e515bf4da0cdbeca11dc3c108a21beb1bde73d4664d5bc4c92993e8d7d7cbf"
            "220e7b3e0502ba3e466a11be57d5803e94f0063d73a4bebd098dbdbc917a2f3ea425e5be27b4503ebb31373d2714963e8c6b58bc7bd2123d"
            "5b5b4cbfcb63ab3d094c193c95bd7cbfbf79843efb8ea33d9e92193e15e32f3e81a1233da0805abfeb80fbbe43aa833e13be55bec237913d"
            "7a9d293f7f578abd7e5a85bef1cbb5be9785c8be298839be5723503c6439423e0723a5bd6d9482be146d923d55cc0ebea21193bef4bc1dbd"
            "09de80bd6c1c02bf77c775bdd5f6d8bd169ad23db15e903d5df319bff90097be6419cfbdd21f693eafaeaebda33fecbb162cebbd996a5f3c"
            "a9d952bc729128be30d9313da8fdb43c6e9faebeac4f383e6e010ebec4f398bd6642a6bed461fabeadcc7c3e8183203c616dbabd27144fbd"
            "ee37263d95f89cbe76e528bb4233393e08025a3eda90a6bd60072fbef58895be0b7b153d9f3ab43e97ff423e956f053e8c7df33ca8f5efbd"
            "a8dc473ef37c3bbf9cd995bd73e361bde54593bd7a17d4bdd6e3103e1ab5483d22b5c6bd381f833dfcbe8abe51f0c53e71a2eebe719b12be"
            "085e12be79fe233e8e1ca0bda3206dbd88a942becf38923d1197f4bc77d1b4bdf868763de2633a3cd08bcdbe41a4fdbd8485b63efdd9b0be"
            "548735bea40d90be3048fcbd04dce93d0b0f24be26b08ebe6418223eccc0a33c518311bf84568b3ebc18f53a257ca23c56dd98bef1c0d2bd"
            "b01ce0bc8783003d9a4c5e3d3839a63dbb006d3e50fc743e67f87abe1d19a03d56d97d3e12ae11be2c15ea3c656112bdbf4f393efb7fbdbc"
            "0dd6e1bddc2ebdbcc9977c3ec47aafbd9875833e54897abe57a3693d5f73b23e2aa5e0be8bb226be7a10b8bd535a3c3d6ce105bde744dc3d"
            "01fb3fbb956a9f3c695830be563b8cbdd0f0a0be77d562bd2bedd23c0c01fabe1988a3bd82df2a3b9556d13e1d19c03d0181c23d04d4acbe"
            "9e6399be779a67be877a77be4e66cf3d7804c53d4357263e80151bbd2dd193bd4839753dcfbe44bfef6301bfbac0aa3d7626023e9eff16bf"
            "4a455a3ef7f1113d01be2e3ed923b13d2ecb963ee2fcfc3cc6d091be1c48b2bd429334be6aab143e4bef2fbed553cdbb66dec2bc779634be"
            "71b0aebefc353fbea5b3a3b924e2cdbb1a24a0bcb53fdb3cc267d63d749729bc74b3ccbd801713bc6f251b3e8de6e43de6b26dbeca86a6bd"
            "7c6179be777497bee9b459beb75e28bd43c0febdf0779b3d7000a53d797cecbd937afe3db67b3b3e94e37b3e94f2bebef3e0433ee9d58fbe"
            "63517b3e59078e3e25b5483e405b173e07740f3ec7e0603e33bd3cbdbb344bbe359a2a3e93f754bdaf7721becbddc83d9013173ec725cf3d"
            "72edef3cbf47a1beb1cb16bfb823173eef233a3ea33886bc8ab22bbd5060403cf3d1063e53404fbd53ecfc3dfd79873d9ef01bbdd71fedbd"
            "5eae93be42b39b3bcb88ae3c93d2b03df292903c684100bf71a6a7bedbbea9be0a7dc2bef9c895bd137aa6bddd1773be16c141bf0f4fcbbd"
            "45500c3d4a2177beca32a8beed7418be758d423e7af613be09864b3e587388be8a94c43e5012aabe93c852bef7b61d3d2d1bedbea59a1cbe"
            "166be1bd52d538be7b26aabdafbc7f3ea3c30dbd017c953e6161283fe6ab98be0454e13d08964abb421cbbbd8f49c73de4bda6becd1ed3be"
            "3f3f023e2b059c3e379468bec73e293e3b0b7c3da3f1a23e7b6f0ebe7fe5893ed1870ebf15fe5abed1f3213e4894553dcf71e13ebe4ee3be"
            "78f30e3fcca268ba278cfa3d2ceb1c3ee7e58abe0eedf7bd0881713e37f2bc3ea3274c3ed340fbbd9df39b3d2209b93c9559083eb2fc373e"
            "1e079dbd6c43013e483be1bde120c53ddc1dd8be1ee6973e25aa2e3e285c8c3cd87474be607e20bdba82b53e7dcc443edc803e3e15ded9be"
            "566d103c53eb353e1aad683da85f7dbe09f196bb4f3badbda683d23cccdd4bbe2be855bd89c342be2298b8bd1111a1bd71703ebe773d7e3e"
            "b791293e06b017bdf1ed03beddccca3e89450e3ec4023fbe7412bf3dd720723eb5e389bdde9394be3eca923e48b8febe09e0e3be9a0708be"
            "c5ae243e437801bf279280bef0da543ef493683e695203bee9fe803d34af0fbfb5a00a3e1401f4ba55a7873de1584abff86308beac2b78bd"
            "70b6903d848c613bb20015bf8c37923d3eb263be64d28cbb95a6283e3dc6d2be2d8375bdc906e93d079f93be29b8733d0c68a23dc622a03d"
            "c4e77bbe3aaf96bd06d5bdbdff01cdbd6d7209beaa6f6fbdae1676be18c3c73e8316963e255774be6799a1beb3fe19bc3840eebe14e25dbe"
            "26afa0beee9e8cbdc67cd03da9ced33d458b053e909dec3d4f1d21be86522ebe8bd651bd6088253e3d1fbdbdeffea13d04c28fbd76bfd33d"
            "3b008ebd82f514bed7ce863d71560f3e8a9d05bdab9a563e7668fd3d2e6cccbed1cb78bcc9afda3d96f224beb28d80bd1ae01f3e01de373e"
            "2e7453bb9bf4aebeec48a43d798e71be260c86bdddc775bda3ffa3bb71d37c3cac4d54bd65e02bbf7821f9bd6a4f00be485d22bca64ee8bd"
            "47f42fbeb5d6f1be82bee0bee2b1963ec38804bd234d423ed2efa23ea88bf1be3d1fc4be5c2248bd82ce9ebe4a6b2bbe8069003d098d563e"
            "d06f0c3dce1483bdbd1862be9d3757bef9a3ca3d8804103de7f2a0be6b31efbd75ac48bb8c95513ebc1033be0d2f2d3ef2fa173e4d742e3d"
            "59ab23bfe5bd07be3dc353bef0c378bd307f9fbe062682bd587683be7c53bfbedde227bf69adfa3c5f67913e3ca11abfb2eb453c5242773d"
            "5fbaafbdb6cfd4be56d5d73d6aac81bd45bb89bef9d5c63e68732ebd00e301be4b669ebea37e5ebf963e88bddc7338be8fdc8cbede1cf13d"
            "53f4673ccf7b58be09796a3ccc7c5ebe6af9cc3e82d7863ea2668a3cc240543cce1be7bd4dc17abe20e318bea2b9053edcf481bbe87e08bf"
            "99621abef746d6bd2011bdbdff99563d37b6a1be6416fdbe4f76e7bd9f6b25be24b221be956d993df253c9beff13c03d8cfa453e38378e3d"
            "c2923bbf9d1d5f3d01194ebe2b3b94ba492d91be6e6621be854acf3ce480eabe406a8e3ef3dcaebeca6242be9bc47cbe67b9353e62778ebd"
            "da4b753da48aaabc3b4165beac022f3ec3aafabd632352bd51b364be3aec243e3eab853d68d9b9bcd27afc3d21610d3eecbd5dbd203cb53e"
            "88d9cdbd09fadcbdc52650bfa4bbac3d6fb785be941ce0be193a433ec78884beaa8088bed1860fbeb70b503ecd900abf086a8dbdb85a323d"
            "0a77943d1c6c29bf2145ecbcafb3733ece0368be0f709fbebd41983e45188cbe432684bd87ed4bbe102fc9bd9a589f3d184204be153a66bc"
            "db716dbc7eab50be36a590bde16ee83d29b592bed6c25fbddb964b3b19af7e3ecda9413e25ed223d848d933e810946bfd70d013ed94b51bd"
            "c87813bfb4ea323e42c6553e5a2a2f3e60b80fbf752f10be847c33bef1b9453df75ded3e9cd3afbe4ea6043e487ef13e374fcabd7d3423be"
            "4cf48b3de29f81be82aac23ca2830d3e4321cb3d8f7241beaa36973ef58c6abe5bc26ebe2fbb8d3e9f576a3cbc4353beba3fca3d90b1c93d"
            "6cba5b3dbf31813e91263b3c0a8dd9bd6fa62b3e1be5bebe9bf4243ef11a75bd2bddb8bda681863ea6f6823e84e70a3e45f87a3e575980bd"
            "1f64303ebe75073eb2e9b9bea0c3aabe27d630beb5a0733dbc62873e89a92bbe4c80503ea363213d11df76bedcb38b3ea44e2ebee1400dbf"
            "7119703b2d46ad3c90e08cbdefcc8bbd33a65b3c431e88bdb252403ed0f1063e0e254b3e3a36dcbdc42f1d3ea3c9ecbd8c91cabd6426c8bd"
            "e35e75be7485573e74e7cebda718c53c9936f5bdb67033be3a82cdbc5d0965bd16d10f3ddfa4483d9fe32f3b69fd15bdecebd63c1789183e"
            "2b23783e2166e23d9e74073d71f966bd4fa839bec3d2803db09f95bd4961babd59239fbceec409bf5198a03c2f93c0bc4ab74bbe048f03bf"
            "f245193ead7959beb67588be1660223c843404bd125c203b9dc78bbe38662fbe63f02c3e02f220be98efd73ed82e6bb81101ebbde5f7083e"
            "a71dee3cc187283df80bdbbef6c2893edc4a77be8e60d3bd380cdb3d89d7babcd7ebb0be06b5703e423c37bde1c317be32c91a3e8e56863e"
            "5c1de63d87c288bdb5760b3e59a880bcdf279d3ed9eb78be16813ebe05313a3e8a4912be44498ebe9de283bc048810bd42e8033e1c9a8abe"
            "70bea2be0ff7893e06f6c3bd24b6a9be631f0bbe60c458bd8edb9e3af81a053ec552723e6e7de1be9dce6fbe5cdf863d7be3a0bee95dcd3e"
            "01c98c3d9e5bb8bddc0c46bef2ff59be46f5943c063cfcbcc85965be6bf70a3eb907f0bd59dc84be007a9abdf5e6313da40944beca2508bd"
            "845b2cbf72d0563eeffad1be12d61bbc66780bbe676f953d6b1dc33da65c30be7f4958bd405dd7be38725f3ea1245cbd4447bbbea7b728bd"
            "17395d3e6e396e3e060203be6806763b31ec3b3e19bdb43e40f557be35f9d73e846f433ee50fedbdbb17fd3e0383e9bda6d0283c594d593e"
            "d53d5e3e174b3b3e334d8bbd55c1763e79f31e3e2bdb833d9877c93cf335d33cf62617bec1f8a4be68ab82bd22bbe53de8d4c0bd657fc7bc"
            "9bd3053fe1bda03ef6d009bb0caa07bf5e4c81be3e13dbbde270b03eefd583be456c0abec41de7bee05231bd295730bf4a3846be0173a03e"
            "2c43103ee9fbd33c56fb403dc6abe73d4c30babeeee14fbee0229e3eea6ba2becfdda2bdbe9c6b3e8180803d7101f9bd5649ddbdc4ac79bd"
            "8ab6d6beb497b13e654431bebff8703e00570abe4c4c1ebd57f788be846b5ebdaa8e7bbe43de16bf04f2763efeef503e44dbefbde06d89be"
            "db81e6be52649abd309bdebd75802f3ed81ccfbe9d8f0e3d23b8853e17ae01be6df4c2be82f8c2be505243bec79b7f3d4f9191be5fb08abc"
            "b130cd3d7e6ea33e7ad5343c0586793d994581be56bc7abebb57d2bc0d5e04be817bad3da290ba3e074bcf3ed64ef4be4ae3493d04f7ec3e"
            "afac9dbe4581873ec74971bed526533e082222bfa506f7bd4200a03ea991a8bdbceeb4be32859abe770ab6be224153bf50fe16bd85825cbd"
            "be5307bfbfe148beb25bdabe2eede53dd281bdbe9532ffbd66be433e95ee6dbe713f373b237e753d66e3c3bd6abbdb3a5f67983e4adb54be"
            "8ee383bd7386a2bd6ccdf9bc6c47d0bcfff0803d8bf9b3bde4810d3ff985a7bd05a28e3d6c988abeb749243df1faab3d71bdf2bd2dee95bd"
            "9ad616bd7a061cbdc3fd963d18cc013e79591bbf4f1967be8e9e39be194632bd410e813ec75129bd30aa3f3dc01add3eb813d93d5f44a03d"
            "925bc1bd22f16ebef43ed2bd8832173d6da7ccbce5fcac3ee7d6923e9fb2cd3e7ba1c5bdceb273bd2448293c4cc138be9fc2e03a7bf460be"
            "8b5e48be3699dabd7908d23d99193a3e570837bd2ea8bf3d2ad013be4552cd3d8e882d3e180890bd76beba3e35ec13bd5c69e2be9927bc3e"
            "23c1d4bd6e21e63d267195bdc28de5bd27509abec2a178be4f4659bff0b01f3e0bf1cebd1c2c22be41e654be5cd074bc2ec5b53c7a979c3e"
            "bf4465bf658817bd070589beffeb633e367f58bf226bcebdc23fc9bd5d07913d9e4dcb3d3c292cbf60fefabd8509363ec0381cbe45b755be"
            "5d5a28bef72be2bc82fb42bd0a6e673e39d32ebe330b93bdb76e33be1ba574bee0be6fbd5d25cbbda229e6bd311b96be2d84ffbeee2fbb3c"
            "425dffbed2e640bd18039dbeaae6c73dbabac23e9f043c3eb9be043e3a8b133ee86995bc8a9ce7beedd76d3ed3c5babd5d0dd03ddc3f2d3d"
            "47e6a2bec09d553eb657c83d0f4e8b3c65d7ccbeb8934e3df3e19c3e654dc4bd19e83dbd0296543e86cd2b3f45a00b3e1bb5243e459a3abe"
            "6bea3d3e70349abeea039f3e5057a3bc57ee093ddcb8ac3ee1a3cebdeb14a53ea18241bd0e62fb3d5b8d00bfa7689d3cab07003c9a75b3bc"
            "7d9770bd0dc0703ecc3a4e3e7c6174bd642fc2bda2c2d33d57a305bea7cb9d3efee0b03db0a0c83db5e6f43d821bc13d27b2e53df9e054be"
            "598cdbbd1852233e84bf73be4308ff3d63c0ea3ee15712bf767dd93ef89f5a3e6c4d91bdbbaaf3bd835e4a3ef4e98e3dac2237be892a0abf"
            "712268be3579493e4c15b13d233f073ecd8f743e77c654bee3c5593d4f29423e8db8813e774ca53df87c6c3e55e868be227427be3b478e3e"
            "caf62d3d8790edbd0e0fa2bd56d0013e1100f63c3ab8583e867fd9bb1ba8073d3a49abbed010d5bdc1039dbce662da3da17e19bef03d9b3c"
            "02e0d13d32d3133e0517263edcd9e53e5066913d60a85e3d508a0e3f846ecebebb95b03e3821d1bd0dd5a7be41f9953ed690c5bd487a4b3e"
            "9fc6f4be31fa8cbe984b48bd5629703d9d6146be038515bec8eb893e29218b3e57a2763eee884dbef9d8943ef87d07bf921938bee5ee03be"
            "e516193e8c87203e30fcc23ed3c0ef3dfae88dbe137416bfcb232f3cf23984bc3002a9be3ba94bbe167623bfca7340bd55d90f3d63d3abbc"
            "b819d0bd8565933ec512973e139084be056a13be55fe0cbf7a415b3ef3cee63d4497ba3d277069bff87165becbb32fbe5ca8eebd87ae093f"
            "0b9a8a3e5e829b3e3981da3ea41ad1bdffd831bf8efebebe8e25213ecbd605bf1fe6a03dbf6211be2f8bd43e7d9a1d3eda48cebe67aa8fbe"
            "5c4c87beb354b53e7fbf9f3e72e80e3e3c1b4dbe10b3ccbc7ec0b03ed52439bfbb79a1bd261bae3e13cb183d1f99d7be9679783b8fab3ebd"
            "2cef033eb46b3dbe7bd97bbd244e02be64447f3e611ce8be3f4174bedde63b3db277633c782918bef0eb50bef384f1be5d47b5bcfebf613e"
            "66e98bbe336c20bd90dc693db5549bbd082eb0be62af48be35393e3eebc217bdb3b87abe10d6a9be161e0c3e596e8a3e559e8c3da474b0be"
            "38da3d3ebbb81dbf8f196a3c908330be4aa6853dc611d5be3ce3933d63af1b3dfe473d3e55505c3d7ec4503e4897be3e6e58a23d192f483d"
            "d049993e058f87be6104babddb234c3c387fca3dc95ae3be507999be6074a43d24aeac3c5e1d04be5547f2be2b9cfebd23c7923e76a985be"
            "073c0a3eb67baa3ec2e8813e96ec6c3efd5cbbbdb0a323bd83e5dd3c64b7ca3ed38f89bd9f319abdc7c5033ec556b5be100416bedc6ec5be"
            "1d0cdd3db7ce93bdda655a3e5176283d52fc13bf87279dbe9ad0e4be2ff975bd4348a7bee5403f3dc2f08bbe02d668bda0da8bbed1d06a3e"
            "4c5e273cb90c86be4fdc94bc39ec0ebf326bc0bd2383f13e7cce0f3e9886853d979037be29ad26bec30177bef5dc5c3dd05a273ded0baa3d"
            "c80c5fbe8300f83d74b4b43dbb490ebe4e1a09be08f7c83ea237713ebaa3383e29a84fbd7ef002bd09f77b3e3b0c953e4e4ff3be420c4a3d"
            "2f19983d9266c43d6569f23d3b41493e1e09913dba80853d1d907cbece7d2ebdcab156be306565beb4922f3c9ce29ebe5a42fa3da30888be"
            "f7e8993ec2a61abeed330cbe174c7cbda6b60a3e7124a1be826d1bbe430dcdbeaab607bed03273be8c4b8b3e6a4515bf4358073e20500dbf"
            "04dd23bf3cc83a3c2bc8843d10e572bd55ac5fbd9be9cebeb721543e748bb63d5f07a53ee774dd3c4424dfbed6c3a9bdeeae02be5e0db63e"
            "7f243b3ccd446cbe95c0d2bb236d50be8bb3f1be0927243ec54596bd779292bd9ac5f53de2a419bedd5045beddc1113e652b133e919368be"
            "71ad783c5f0a81bc111f3abf26e746be8ba117bee9d503bf654165becb74a8be6f33dbbef61cebbdbc5d26be211985becf60dabd443231bc"
            "639a313ef48336bf8ae0063d0b9314bfd3ddeb3daac4183efd8ae93cf9eb9cbe21fc6b3e6bf8683e2338543e30ddcabe954793bd126d3abe"
            "f0b00cbee3a2173e332dd43df748eb3d780b523dbc8bbe3d0c7600bf155a05bf31ea903e75503ebd0a2fe33d3c4c86be5480fcbcefd70bbb"
            "f91269bdfaea0dbee62e29bd4f36ecbb3861b9bcede1393e2f83cebd4344123e8678a23e685f3bbf02fcf1be93fdd43c8341abbe2f728ebe"
            "1d8ba23c41916a3d9c3d8fbfaf422cbd0afca73e1f5f50bdb2951fbf7a0c193ee5919a3e758adfbe1b66c3bd7ce3b83d0659d03d9b1b3c3d"
            "5e6d72be15dafabec5bc4c3ec77a873dc0a391be2a90c1be94d7c73d74878c3ee03204be8eb9833ecfb1a03e26ffd9bdf16ac5bdc93a05bf"
            "04a09e3e838f433d1ba297bea95182be6fc2cdbc8c35853d60c1cabdb4abb03e7b7a123e8031ae3d6dda1abe3b0f193eef49d83dfd273bbe"
            "64b34fbf45cad53d1bac8e3efe4993be8d46103f1b66a8bdd17749be2f15cd3d636608be96c8b4bdf67ba03e8cd2483e9c7bacbdca02973e"
            "88d1033fe756d1bd32fe2a3ef502e7bcbcefedbcdd442cbefef0bf3c999311be8b90103e576e7a3c3543c7bdf7f130bc9ea784be290269be"
            "3ed5b93e26895f3ed309323eba2384be669626be2412b3be822f2e3ef02ee43c014db0bd574193bee48bb0bef43898bd0ea8413e7cce243e"
            "84529d3e5f18353e7f90843e8da9ed3e70990a3ee4af02bb2f6fffbd2359913ea3cf4f3e44965f3e24071d3e72251ebde1ff3bbeb3519bba"
            "8749c23e713fbb3cba4afdbdeeeea73e9f4370be5bf5e4beb1e8f13d35a0053ef32e913e8a0e90bd01c4b03ec9f68abe2196803e7f25673d"
            "d4f106be636927bf8b83a6be42c2573ec5007a3df78c60be32757dbe2381fe3e7d5d5bbda21881be1cbc9b3e2cf903be18a1ddbcf947023e"
            "5c3d843ec1e32abee2a3633e15db953e93cfb7be787231bec2f809bd4d4e3cbd3e0ece3dcd7ddcbe471e75bea52182be581255bd164ba6be"
            "dc5695be3bcead3e7b41f1bda3cf25be184efc3d2764fa3e358752be049bf0bdc3e9033e84ec1fbed58fb8be2abfd8be1f26c33d21fa2f3d"
            "372169bd785d7d3e4f668c3d935554be09199fbd225db23c498d25bf5b6ba3bdfc61a9be6981bf3e7abebbbce7eba7be19c15d3eec8af33d"
            "3e0a1dbdbf05b73ddd18debd9650f03dd73d673ef05a26bdf63b0d3ec6fd0bbe6a6a79be3573c63c98009b3d0a2a083eefab7f3d341ca6be"
            "63636cbe31542abedbd263bede9f1abf585820be08447dbefea796bdc3977a3e05228bbe3bd630ba0370513ef74b943d44ed28bf8b00423e"
            "63c796bd51cf5abfb3aa8dbe0c29a1bd9f96603e558f75be6d2302bf726b4cbfaab6453eff0034bd6e6859be14a15ebe1fce98be3c9022be"
            "61aed43eff4f573e27c52fbd977f8e3d60520bbf6ebdddbc2871973da80547be3225bbbc9d2f473e31f140befb58c1bec21eb9be1a1b96be"
            "7946073eb7220abfb1efcf3d2ea751be8dda54be8223cabee14eb13e90e540be1fd0eebbf3c9733d9d581fbda0769e3e2fd9b93e2888b2bf"
            "a76cdb3dd87f713edef2cabe5b497bbe84e7463ecbfe0abe0e7cf43df963d93dffe1a53dd4fec23dd85ba9bdd4213dbe2103b93e1a500abe"
            "09d124bef7978fbd9f30fdbca8810fbf570a88bd6ae1023ea69115bfe05e97bc22ddbf3de5f4d8be82dbf5bee2f866bead06293e5c1b8b3d"
            "9ca327bf2338d2beb5eeb83ecf496f3e5f5a10bff0f81e3ef80e0dbec72c28bd6cf295bec538cdbd97294dbcd606efbeb378cdbd2eb9f6be"
            "7c12f2be5a15e93dc708c53dae77053cef3c163ee1e277beea5d14bf5653b23ef7dd093e9fe854be1a5a81be82fe153ea1dbd83dcf4428be"
            "bb06b63edba567be7c875cbe7549873e62026f3d3d27053d25b435be2f68e9be2a03bebca06bb6be91f0c5befac9d13ce163cd3dfd8ce8bc"
            "bcca943e3f91a6be001b66bddd82f0bb1fe8093e93d11fbda126873e3f60b8be86764cbe62f9eebd7c6b0c3d44a545be6174e8bee5928abd"
            "c98c813d11e81e3e9b9e8b3ef4b2d63da7470c3e8ab166be53cd163d504fc9bec22140bedea2adbc65770c3e56eba43d696a96bdf6aa983d"
            "dfd8053e1aabe0bef6191ebeab498a3ec6dd2dbfee4c343ece7455be43709e3df1b9423e845aa5bdb6700f3ed2724dbe640ba53e2ef8a0be"
            "6411d83da62cca3ef2aeee3cb5e793bedae2cc3dbc6820bdbee65d3e530fb83d57bf05be3f7038be9316773ea57f9ebe534cc6be58273e3e"
            "47bbb0bef920223e3cf6153f29d345bebfc8d3bde0d9f13e1016293ee62df4bd2ae25e3e804d22bf6853273ecab7fc3d8390713d6f6f2a3e"
            "d86f78be7413773ed3deea3d88652e3d8336d33e3053a1be473b47befae5283f3a0e93bec068073eaddc1d3d5ed4dbbe8b87753dd9dbbabd"
            "db5fe03d9ffeb13d4f3efe3d3d39fc3cb73f6c3ee277d5be77b9f83e6a178c3d0bf7753d120ae33d7238a93d270c1b3e0ffc5a3efca800be"
            "69cc4dbda10e55bd3386a4bde6a5c63e26cb8abe581fdbbe611d55bdc9e6463eff4645be4a1867bd91fe07bd8814563e382c993ecadcaa3e"
            "88138c3ef195d33c9af1713e60bd0f3ecb46973e0dd4d53c8ecf273e702764be55b1d1bef893f8bb1af226be18183abe8850dfbde7ad523e"
            "9f1d46bc2fa5963e2e27283e193010bf9464b4beccc5bfbe95ddb43db96d15bd66a4323ee2ab053ccfc950be65771ebdea65bc3ed6b569be"
            "a2e9563e349d453ebf4a2fbe1883a43e5dc92bbdd40620be165a66be4bc3c73d63b092bd8e7acd3e805cdfbc6956b7bdda50f1bec672cd3e"
            "28fd49bd3f2e973e08f38fbe0571643e1df78b3e4b74febd88de1c3d5f6e1abec9f6d93e0e8fb0be448cdbbce41f993ecf2907bfbb03d1be"
            "76d1d1be5b896d3d112d843ea43b81bf095839bf4511853ea835233e1cf600beb5cbc4bea69406bfe230b23d589e85bce69f9a3de99159bf"
            "31eff0bd89d4cdbd"
        ),
        "<f4",
    ).reshape((96, 48)),
    np.frombuffer(
        bytes.fromhex(
            "7aee403e616a823ee9eedf3df6da17bd90b3383e7d7c1ebe0e63f7bdbd650c3e0aad1b3c85f67cba0127c43c74af033dcf0725bf4d5c8b3d"
            "85879a3c3fac4cbe8e8b123e1cf6edbb304098bd701aa23ef6069c3e2bad133e3aa52c3e14dafc3d99274c3dfba30cbf591ed6bee494473c"
            "b84f163e67af083e94bb8fbd9753fbbdf20086bef3b218beee28ddbe1c5a25bec7ce4e3e5bee803e6ef05abe3d553b3eb3d28e3e103dd9be"
            "0d7b4abe256233be2740793e58f58dbda5a461bd470c3fbe"
        ),
        "<f4",
    ).reshape((48,)),
    np.frombuffer(
        bytes.fromhex(
            "93fc6b3d6c97acbef946a33d5aca363d3f19acbe19f3db3c01bd0ebe450260bcad1653beacd726beec87463c864937ba8aeb143bc82ac5be"
            "e60dc4be2d65413e8c72373d0c5f29bef3195cbc3c8733bca33a153e13f4e7bb5980c8be55b71f3c34df5f3dd7b5933d835b06be0e170b3d"
            "c4f1b5be9d5f553e2a10f9bb6084553dd51ecebeb9d819bf3aad5ebd3a0f2dbdd6b7623d9d6b1a3e6a751fbe2133023e170dd53dfd25c4bd"
            "42dc9dbe626f8abd7372a33e019bee3c71ea4ebeef8721be5febcbbdabebbb3df31506bede71dcbe7f31debed76291bc1f423ebec576d1be"
            "4072debde287c13db730c93d9235713cec1605bdb8a228be352b14bfb7b823be30079a3d9d34963d7bac153ec2355b3d781a90bed1c2afbe"
            "aa55d8bdf23fc83d109a05bed95c073e84dc00be575ea8bea787333efee055bebe31763e99e807bdccc03abe53885abd7235163d78533bbe"
            "074c743e4fddb8beea8b84be23e3afbeab60043e3ecb5c3eb5a8fabda739013e29f77bbee32506bdaf18febc67b6cabd110ee0bd1dbf9ebe"
            "baaf2d3eb5bbe5be417f0bbf978343beaca801be5b17c9bdba87d03d4f268c3d7acbc33da5f3e93bd869c9ba66a8edbd37f70abe000537bb"
            "d5474c3ec358a1bc32a5293dfd141bbe7564053d3d543c3b2832d6bed8f46fbd4d81133e7a64413e2e69dabd1dea623d2d46ebbec47862be"
            "202e0cbeeb13a63d01ffbb3d3c0eb1bd624f2fbe32b9693d0ba62f3e95b14d3e37a78f3e4600113e12189cbd819a103d6b1fee3d07ac30be"
            "6f09953d92cfc43d0e9f783ed977fdbefb7d91bdc0c7933cfaccdb3dc68bfd3d71dc293eaadf803cbeee5fbee8af66bdcfffb63d5307a03d"
            "afa85b3d18cd50bdef8b673c877be7be3b77eebe076801bf2f6f823c2c20bbbccd6c343defb85ebd50b0abbe918c0c3e338956be5ab5b6be"
            "31ddaabdba1b97be0dc8d33dacbbb0beeac5dabdd93d1a3d32efc8be2f37973e69893bbd195961beeffcc53cf85b953e5495d1bd42ba263e"
            "e30da6bda2c6fb3ecda752be4123e6bc6d5e573dc8ee21be6601d6be6d460fbee436c33d5c71bfbd666801bd3c7cf9bc0965ce3c7a86ef3c"
            "5e435cbedac58abdf3d91fbf2de0bd3d01785d3e8176913d3c24a6bcc958a93ede0392bdcb7c0fbe6139013eeff80ebf1f960fbdb1c5273d"
            "0a6c843bb3b63f3e592f093ee982d2be2064a3be173d193e30322a3e64d3213ee09f383e424fa73d896494bde3168f3c6c3096bb4c3f1fbf"
            "551f503da7d4983ceb5dbdbd11ffa23c32613dbd6c73663ea2f009be63ba433e124bb43d15241b3e409247bdb663a0bcd621a53d676d21be"
            "6d6a393ece457dbebf021e3e0a06343dabefd83d6f2a6d3d0f88ae3dc3f4bf3d65ec74be29de063d5d71993d38e9103e4eed93bd2f4aee3d"
            "70860e3ea0baa8bdaf0d3cbe710eb7be2ec383bbe5f8183e3663b73dc49d19bd0284393e75d7153d7c3d293eb3b0b7bd0699adbd41f9b63d"
            "b7b0363d94a4c33d5231a63c8f24a3bda7bf01bd04b112bd406f603cc4f7f5bcf8b69c3d6db12ebe449180bd7287fabd83913c3e09c486be"
            "b6263dbdc66d85bc7b875ebe74db013da9294a3eb3cd9fbe86cc41be17a8d33dea3a9a3d2d10df3d5f7ad8bc33d23a3df6b8c9be91993bbe"
            "be6bea3ca0191abb2626d7bebc1ea13dc43026bef680d1be598a843ab9cb8dbe712c90bea6a94abc1656f1bd9dd3b33b77291d3eeff2f3bd"
            "7b28363e1ce1a53d81ff15be4f15b73e2b5d353e649b003e48690b3e14f84e3d16600abd4a68413e63180ebeb9e3353eaf4da6bc1b8314bf"
            "e4f2453dd28f4cbebc2682bec0883a3e11fac5bdc988283ec1af223f769c4f3e3feecb3cc74c4bbeb7685fbd09b6f1be8bb59f3e6edaf1bd"
            "59ac23bea820ec3dbfc7b6bc625493be60bdaf3ddf2b9fbeb875f0be63dbaf3c5ba1a53d1f8cb53d80c0f1bdefaf093e233b82bef6fc573c"
            "d168d0bc10d3efbcf45223bc8e3619be2d53953c25168fbd5e16c0bdd31dbbbe4c66d4bdbddf08bc505d90bdb8770a3eed8218be4c658f3d"
            "8d081bbe809e26be7ff8543e451f32be6903543d6c4f0e3e346cd03ddfaf8cbe699f593dc29a56baa9e8bf3cb10df1bdec66b73d36897f3d"
            "a2ef743d4e11ca3b7132193e92822d3ea77649bdf202cd3dc35ba4be982ba3bea191613ee4509ebdf0923fbeaa4715be2d2548bdb56c30bf"
            "8ee743bde17675be8bf9adbe948bfe3ee64afc3ceead113fc068333e8519db3d1302803e41e28e3d607c4dbea14d263e27992bbf4ee57dbe"
            "ef80cb3e2569003e5514f9be7bd6e6bedb58d73d478d93be906f433ffca3e53ba0d43cbd4090143f6cada73cc919debe738e653ef6da8dbd"
            "88e28cbe664801bf4f3067be8d53c83d68c3223ec520b8bda93014bf8b8c29bf3d87823efe67e1becffe41bd58d47d3ec4bab6bdfc6fb0bc"
            "383272bd11a7b13dac64273d5258013e52ccb7be7c31aabd700e62bd51b5a03d957b97bd06d8a23dc80ca2be3c87633eed57e1be21f8073d"
            "5bb643beff02133e7860e1be94aa01be67426a3d85f77cbed27d42beeff6903ddf90813e4eceeebd1dac5ebe53cfab3cb0d0a2bcbec68fbd"
            "7f71e4bb2bb3efbeca05c5bee4f0423e49c4f7bd85c6f73ce74fa4be8de75cbe02781abe6ec985be7eae68be6114febdb06653bd9800b2bd"
            "498b003e113ff9beb752b4bed453a8be766570bedb71fd3dcf21e4bd3e8e9fbec7a0c73d745c2e3ed64eab3ed4b492be00890bbc1250f7be"
            "50f91f3efc68693ea8bb59be462dac3e2ce1edbe4346313efbabdb3e8f4d3bbe7fd29abe2751723e315dbcbe4592043e46260d3fc29eacbd"
            "383279becb666bbe713a643e81996bbe83c2f0bd066c0e3e9f76183fe9f3443e59bf5dbd30fa03bec88a62bd6afec2bc8fe5843d4ed8acbc"
            "4e85eebd3dcd243dba4e93bee6d6fc3c8fc235bee1d3893be092c53d2b6d153ed35bca3e7404a3be1a9095bd8329da3cf1ed50bd2494953c"
            "e0296dbd65ed9fbd407525bd2ccb22be79bf8dbda29b9c3ddaf3bbbe87a586bc73e2543e5f218bbe2c85ccbe9a6b85be0e891d3c0d1d13be"
            "45d09ebd3523fe3c87ece0be780713be4eb566be14697ebd96d19a3e03f6bd3d9d81f9bd7202323eac7dbebdf87013be1f24353d446f8abe"
            "0014ac3ef6431d3b8fc9b83ccf26c7bd5a272f3ea59a26be635238be0282693cccca0b3eb308c23da560aebd90380d3da199cb3c868c27be"
            "152070be61efaabe77f1c33cf35ab8bee059213e96df2bbe6b28dcbe2a6e8ebc0b0e78bdab88e5bd80323cbe3d8410bd6232de3d3912ecbc"
            "02e600beb7f982be78b6b4be6f958c3dbd818ebd31cafbbd85e8713cf4116dbecc8db13d5bde06bd878746be2110ee3d900a5c3df48f3c3d"
            "5914b3bc14535f3dcddda4be20f3963ed397b63dbec2803e09a331bc45fe77bec7a60f3e826d99bd642122bd8b0c113e79be9fbdcd54323e"
            "d90f50bd4d35cc3d97b60bbeaf9ebbbec897663e36c21bbe9d77ae3d050e243e7c1700bee30a30bdad8883bd6c09433e0517e7bc7bbb033e"
            "40c221bf245c18bed7ce2dbc7fb0a93d40b47e3d2860313e7431edbd86995fbd272ea6becde120bce503c93d13b685be9b049e3d2048273d"
            "d0100b3ee7153f3d75ddf83de57b213e5938aabcaa9df03d300bd8bdcae096bec4f3563e94d2ccbd52ba91bdf595133e13cfb2bee277c6bd"
            "8bf5a13df2cf453cb899833d365a15be2c74a2bdac8c4cbe9edf333c297cb53dfd4a6cbeb2a1133eede9c63bef0556bac4d45f3b5e0c993d"
            "a030963d0f63c7bd6b63c7bcb8fea2bd9a852cbd51372b3d50e6aebc59d6303e51d4cfbe8e2fa23dbeae0f3e175ee03c68089c3ca0af883e"
            "2ec7ed3d288b93be1e4c4bbe4f418e3ca494383d69cdd6bdcb9a2c3ea59ae4bee19b27bef04310be6032a23d1c51bf3dfb2c61bd14aa6a3d"
            "1bf4e03b27b8693cf9680bbe4472a2bdc3ef9cbcc3a257be466de23dd8bfb83d7fbf4cbe7e08a3be43d9c53dfb482dbccf95e4bdf783883c"
            "dcbbab3dd1c704bf4d0be03deb8846bcb87d403c764116beb77f29be17e7bb3d4dd2cb3d161f41be213d2e3e1929503ecf363dbeb9e541bd"
            "5cfd313ed2f74b3e336450bd2f6dcebcb13f6ebeb6291abe198ea5becbb28cbe3e9bc93da8e8d7be6b3db93cd6681c3e9a0dc2bea2268dbd"
            "c0775abe8222b43d5dc1ecbe48cd3e3ed02488be71680bbe31eb913d449a08be2d5e9c3e95b730be902386beab0a18bd5dd6273e19cd9bbd"
            "2ada603ef8725fbe793206bed1610ebd5a0a183e5714543edee4b5bd682ecc3d6adf8fbd1843033d245bb0be1d0a62be27e6c2bc263de23c"
            "56f4393d1626c8bd664789be29208cbe488d29bd0656d43df18288be32507e3dc61774bd753a69be88d16cbd3786c5bdb223cebdb7beafbe"
            "739482bee8a080bd46b3edbdb4937dbd4821183e25970bbfebc643be28b1afbee332d13d8c4ed93d410f40beeb98d73d42c65bbebc7a53be"
            "64b48bbe5d8fdbbd1ae72cbe85cc61bb4185123e158861bec468533dc09c28be6163c13ddabdadbe7975803e190fdcbea881aabec94403bf"
            "ba621cbf07a709bfa3a94fbfc214b5bdb45560be136de4bbb29d6abe98c9873ed01576be1cc4bbbee3a3a1bec9db66bd2480cabc512ef9be"
            "1e77c23d69b1c5be380250be98797c3fe366d6bdba39503fe68f4dbeb833253ec0a823bed371a5bea9d37ebd0f2869bdaf6ab6bcd21244be"
            "ce32c7bedeb2b7beccd3c43d3be9c93d6f6c3fbeec22263e5b0c92bded7173be285739be0da95ebe85208ebed01ea93efbb7a8be7f93f6bd"
            "712387beeea53d3dc51c66be81bd74be269286bd3f9b61bee9c4fcbd07755ebd86df1a3e8fc8a33de53fbebd92256ebe64a1003e427af3bc"
            "f567e6be206a0ebe8f354abd486482bda6df113e6986b33cd68e0dbc4af1e7be13f3423d7e2dabbe9749743d4215c83dea7001be6e2e3bbc"
            "70e4adbc19b1b3be4eafa4bd982d783d7ccca2bec9b3353da55311bc8aba0d3d0838103c4a494e3a97a3e3bee3554a3d2fd28bbcc396693d"
            "31fece3db1b273bd91bf5b3d8b42ce3d63970bbeca5801bea86781bf401c663ea1abe0beabee113e7bde2fbfb03d56beef716dbdb8f50dbf"
            "2887133e112366bda8482ebf3d16173e636c093edff9f83df466263eef9c113ed4c579bf6fe0d5bdc10baa3ddf9de03d66a2a6be7c59473d"
            "b16b233efd3dd63d0ceb96bd4ef3b1be69bec4bda442eebd2d404b3e9566c7bee0d2313ee76c42bf9c76183de2a6fabb422a98be052855be"
            "cbcbc8bd4a68d1be1461813e360f473e5089a8bdde2e3c3e891697bc81e217be303e80be5810e4be6ae1c6bdf7d0c43d30934bbd8b6f76be"
            "94b221be1e2d02bda2dde6bd6ad5393de8dd953d3c0f99bcf05dc93cc8011e3e099e223d2abf51be8234b13d8f78913dc0c0e9beacdcb43e"
            "7231c63d20a59cbde82763bef22f97bd4770cf3dbd64bbbd8a7068bd61528c3d43366dbe30920b3da42bffbd0b003bbec25fc4bb7ee028be"
            "7be6833d757a2dbe2824efbec75322bd93c4e73c66c132bdc5835ebda0bc13bdcfc5ccbe3893003e34d8363e7546593e6c0e0dbfcad2e73d"
            "afd58d3c4344cdbe94d4a63c728050bedd06b6bea9f7ebbd6f7ea53db889ebbe72c2b3bdda91b6bd6dc6f43df601a83d474b89bfdd3d383d"
            "63a7353eb03422be4933fbbefc463dbcdfc665bf647d44be19f0c33d069c13bf991cd7beab4cb0be3c49493cd407acbd5e35febd6133b2be"
            "0432473eeee95fbd071c6ebea003433e6744fcbd178d88be7452663d4ef3dc3d5e1b133ee0f960bea59caf3e9d6171bea5ed5dbedd2f433f"
            "9a0c05bfac1d0c3f6fc378bea26eb9bcce3cd53e2467b23de648b1be3a1da93dcaaeb0beb63672be5ae6093f26092d3dfa6a67be65b9a9be"
            "ab53b93d8eb35abe5b248a3e42a51abd9f01a7bd27aedb3e1459a9bd216b773d4b0794bdaca6d9bdb299c3bd9f693abe454467bea05f963d"
            "b697a8bda0dc503dd6f10fbee7a52dbe3e016a3ad1e4a4bd1aec9b3e1461ebbd1aa3a8be838864bdbc9ca5bdb6177ebe36269f3cc21d34bf"
            "864238be5c64003e8773a13b8621623e31982ebed2c7e53dfb2400be38991b3e3a33923d00e985bd6431073dd5eeb63daf07893c876f34be"
            "8d69abbb6e279a3e145de33e1522b0be101c12bfac6982be7ef51b3e5a654dbe616c8dbc8b729a3d26b02bbf58bb053ddb53923e9aa682bd"
            "69c3ac3be39fbfbefa3c003daa06463d7647083e6933803d5010b93d8c2524be3e8cca3d5caf20be80c636bcdb1ab3bddd509b3ef984673e"
            "9b338fbec94b863afdce9ebd015b6fbe0c04c33de2ca1b3d635da2bb7ccaa9be712fa6bd4724a1be7469f1bd5a3dcbbeb3a09e3d2bb586be"
            "feca3bbeb26d57bd1e0213bee4a9683efa396dbe77d9653e42b2f1bed67fcabef714d13c865d84bba7f9a0bea07c88be16f2313d59c53abe"
            "c4ae3f3e8c16abbe418d14be49b709be8d25863ad115c1bd069146bc70921e3e74f653bd9720aebed7301cbe3d352f3e88b24abe3a9086ba"
            "f23b4abe9ed854be58e1113e15335b3da6d8f83bfd48b9beb67c173df37688bd57250e3c151ed6bd5986913de1fc01be689235be9f2184be"
            "de81f03c6ae2543e6458b1be4297fd3dc2b7d43d609f843e441828bd082445be4ef2e43b4b0e06bf2dd9f53df5c733be46514abcc1ee44bd"
            "141f78beda128d3e0808eabe3f0a15be55c1ffbd07fafcbd0a87e73e103bbe3b3269bc3e7b008fbe0ed596bda737b1bd88b206beca4667be"
            "fe27c43de46bfb3ac502c1beb4ae84bd1fe92fbde141033ef5b98fbd67b73f3b32ba14bee417a2be06cc14bfa4110bbf012c38bd8ef8b6bd"
            "2eee8b3e460421be7257a9bebf2edabe710797be91d022be37903c3e2bff33be8a2d64be646a15bfaf0a62bd9fcc6cbebdb7e5be7a9ec13e"
            "1801f6bca372e6bd409090bea9f7573e0ed2e7bd7b0f473e32e9d7be76a59f3cfe54dbbdb403b1be81ca8f3d942540bdef3c1ebfbd2ea73e"
            "b9f5e03ebc8d24bed15cfc3d8f713dbe1160fbbd34a1e5bd47088cbe6f15f4be53f10ebec4a0383ec5dd9d3cf642233e2dc590bd8f0bdd3d"
            "277c393b8f906e3e6bb56c3e684a54bec8dab8bc625c673cad72c13d42dcecbd429c603ed722f5bd608739bc774316bec2fcdd3d8f03053e"
            "d7cbeebd1a8ac83dfd06013dd9af9c3db38ef5bcdc942bbe6b28733da801c5bed632fd3c176879bc50d2aa3e9b2684bd8f3141be7748ba3d"
            "4a3b323e2b07063e2b72b8be2ad74ebe0d5e003e077e0f3db106693ea1cc09be2ef8213dbfacb03cc99bc53d4862b43d53222a3e166d803e"
            "be333ebed50806bde039093e4818aa3dec36f33c813209bceb5c143e3c9f3ebe3cd7b0beb95154be6b3fa6bd2226c83d8edb8f3d1d432bbe"
            "d8beb9bb7ca6c63efa94963dafa971be4aa48ebd53bac7bea9cadfbd2b5b72bdbe37efbe4372a13db4be34bf385e913d5ecb57be0a6edabd"
            "a6d598bea3d6a13d80af04be1e6307be6e8b203ec18ca1be94cabbbde877bfbe389ad63ed36cf7bdfe748abee6573e3fe545963dc606a03e"
            "0adcebbed9608ebe76194b3ed02f3abe6f848a3d7b480dbfc1da043e6e2b1cbe571c93becd8ae9be2bea08bf9090acbefc694f3e230ec2bd"
            "d08a8cbed187113e6cd0093ef27d61be527911bf459564beccee1dbf8bdf893da1f2d03d16c102bf547704bf2efa92be6ad49c3b30426dbe"
            "2dd33b3debecd9bd283b1dbe204e623cfd41e8bdc75db03d3d318ebe1464adbe78f893bd081aa1bd1f867fbcc21e813d762e383fb74519be"
            "5c26dc3d52529b3e1964a5bde934d5bbde09813d769aa9beb5bb84bce1b4233efcbe95be7f248b3e6370abbeccc963be4340e83dc37a063f"
            "563bc1be088d5dbe97e8e2ba97bfa2be1a246f3e215e23bfa5c3e8bd3228a2be55ab503c2f94a2be23d9e83de51026bed3afabbe730053bd"
            "310108bece44593d46a759be984afdbdceb791be539e85be4eb4743d32e545beda0df5bd900bcc3da2f384beef2d4bbe44bb30be7b2722bd"
            "50650b3e8f03ca3e2df129bfd31719bed33f0c3de43a0a3da57d2cbe55581e3da2b3bbbeed0ec9bdd103803df03d96be8cfcac3c3e6fd6bd"
            "699a0ebe7d69c9bd7c031b3e902bf23d43f8abbd31461a3e661888be2933a3bb410b67befbb79ebd53391c3e55a284be94da7b3caf2d0bbe"
            "5b6bc7bebf14163df517443d943024bc91dd8c3c9a3e053e9d0e04bef82c56be131393bc7884e43d18f98bbe5dec603d9588383e6aad6bbe"
            "6ef0e2befcc6d9be2c590f3dd06cab3d6557ac3c89ef243c8aa342bed000353ea91edabdc6993d3b3def9cbe5920673e004e053e88349d3d"
            "98ea29bed3b65ebd2a87a43d4e1a71bed8cf483df075813dbc274a3e7487ad3d24ce6e3eca61f3beab47063e09ec1cbd0ceb7e3e5df03d3e"
            "bdca3b3e940ab73dd6376d3e013b033e16820c3e8a4c7b3deeb70b3e4081c3bc748f2c3eb4fa973ca42edbbeb568d53d14cc9fbe49ee873c"
            "53f3173d74a8193ded5634be887779be8f3543bc0ce30dbe92d5ea3d3786f93d6febb6bef0866dbcdcbead3dae66aabd7d8b443e8e73f6bc"
            "4531f1be0377963e4bc8883d6e3a693c1ba973bcf600b53cddbda1be8ca4bb3e6723053ed245523e"
        ),
        "<f4",
    ).reshape((48, 32)),
    np.frombuffer(
        bytes.fromhex(
            "d962b93dee9f96bc51c7fe3dbf04323ef8ec6e3b22c436be9a5d313c1cc3a83eca5513be80285f3e6ce370bc684f2abee903433fb18c4dbe"
            "b3a3a63e4805b2bd1f666bbd6941d83ded01953e01bcadbe2032633e728abc3d74eef3bd5588aabe63f7af3e31ee1f3e8cc016be332fa13e"
            "f9e5223e0c159e3ebe6f193e66fb933d"
        ),
        "<f4",
    ).reshape((32,)),
    np.frombuffer(
        bytes.fromhex(
            "44ede9bd23ecb9bddbe08ebe9d9e5ebd0b41183d21920c3ddaa9b03c3e3987bd09f9503c8730aa3d459c663de8c2c1380e23d73eee50813e"
            "153e0a3f1b29933e99269d3ead62a83ce60b503d3041873dbdca1f3e4aa2963d4313293e29c68b3dde2befbd86bbe53d762addbe1e7e07be"
            "5351f6be5c7f78bedfbe67bd3ea68bbd91c66cbd7a24febc6b7caebca08212bd2a68f9bdce548abe35eeccbc221553be4c65083ec23441bd"
            "554183bc5a48a7bcb5c1b3bcc2cf61bdfafb33bdccfe54bd8e42c03eb6b3563e57b9393b0e26c4bd5475293a4f5e13be0623623eed36643e"
            "2ef29a3c890d743e8f07033dd7e8713e4d52953e03ec113f2b2a8b3e34cfd43ef6139a3e9e93983e60f286bd270273bd4458d4bb8d54dbbc"
            "8f03e63c2d0f00bd51e5073f051a133ffcd6e93d0c9dd43dd87788bc8dd944bd640acabb5656e6bb99244d3cd783ba3badfa8b3c26c7bd3a"
            "12ac79bdd36f90bdfe08bbbeb8139fbe018511bf5ef3a5be5299533bb377113ba16109bde094603d96fb983c3aa9633d582de53e9c3cf8bd"
            "5315ff3ed45ba5bdbfaaf63efee78a3d2e690f3eef30113e507fd43dfbca133e8d2edb3d40a8183e771661be821383bedb1c9dbdbb39d6bd"
            "6540063d329893be3543813d7adf0c3c7c1816bd0636193b0f348cbb08d1f239cb66a33e7794a03ee09af63e35cc173f65c94b3e8d39b13e"
            "69f217bc282112bdd525c9bdbae4ecbc0b5188bd3147b8bc9395b03e5a9e343ef3db143f7b7a583ea61d8b3ea66d303e450044bbcca0a53b"
            "6eebf03d1dd58bbc9c99a13d60a3aabc5fa1af3d91884f3de555ecbe7aa900bf9a6d7cbf077d91bf131ac93cbf4ffd3c66a2913c8bfd0cbd"
            "59c715bddc34f9bc6505f83e3ba2283e11a4853e1560b03d24e71d3eead1803ec693d03d064f853d7af6913c8d1eb03d8713c73c935fd23d"
            "de558bb72d0a81bedf0f1fbe26c800bfe4bb17be8dbfc1be0b116ebb7f80443c2d858a3c54c8543c73d32f3b24534e3c7e10f53dbe91923e"
            "23e21dbed9ad0bbef7a626bd7b15313de4b252bef6126cbeb616e43a3e6137be1c252e3d746841be61bc1a3fe784ac3e0cb2a13e4a67b5bb"
            "1ee1913e76299ebd936f8fbcb8c66b3b0c8f58bb83f684bd17ba8bbdf3e435bd410781bd258c44be2274da3c3f2802beceb599bd95d1a73c"
            "b865d63c43e7753d883bea3de5497fbd61439ebae30192bdfb7b7abe6dbb39bec9d85abc944cbcbdc0cddbbc497e45be16106fbd39ac8cba"
            "0e409dbcf3891a3c2005b63ceccf303dda198e3e6e3d503e28109d3ee1ee8b3e8bb1c43e567ee53e6da43dbd4c3a9ebd8ad1a5bd0b1cb23c"
            "4b05d43a5e8c6a3b603c88be0c1eefbd47c2c9bee8fb6dbecb7b24be6e25213ddfad9d395d42243dac6fc6bb2ded12bd1f99803c97f7c53c"
            "d6ec033f06d51c3f4005babdc113013dba90c1beba8e5ebe1a09e2bce405e3bc6374f5bc6b3b40bde5092cbda28c32bd4a675e3ed51327be"
            "539f1b3ed8c0c1bd8dacdc3d6c017cbd6975833eb054733e88ad633ee710803ec9576e3e18a8853e14af4abc2c26593ea819523e879c853e"
            "dea2c23e47b50d3f14ccbe3a7b1af5bbb60796bb9e623e3e48092b3ed703363e3a3441bec8b015be69d75dbefc0e4cbd51f0c1bebd7c2abe"
            "a90a4bbb5ec9a33c7e8c803da501a5bceb14b8bda2dd8cbd7142fbbdca6e1ebe60652dbe9871a8bee2a053be57f881be71da603c092980bd"
            "310f45bdb4406f3b68959a3be51bd4bccc2d5a3e4f058c3eb0646e3c7e803f3e44268a3e975bde3e6dbb203d5705043ed43d893d6fefcfbd"
            "0d4b25be538fb6bde41c31be4bab14be1a9a12be4144b4bd5f9b92bee11ea5be7eb7a1bde436d33b12fc8d3dbf25d0bce86dde3c9941febb"
            "693ccd3e05a010bfc628e23e9f251abf180e833ea4db30bf62efb43d872cb53d8a3f673ddc2fad3d784b533dddfeb33d3f1ddfbe2106c13d"
            "ad48f0be0de1083e33f221bf0d203c3c75270f3bb263603ce7bedfbaa47185bc91b1ccbcfccc7bbcb05a433e95c5e43ea748183e036cd53e"
            "4b0b0abe59ecf53d98a3e6bd5c57f7bd869340be54c9f5bd5df040bebdb5f3bd15e9b83d63ba0e3fed6803beb18cbe3e11d2adbe1fa3283e"
            "8a8804be1f4fe7bd42c6d1bd924811bea49c02be05410ebe"
        ),
        "<f4",
    ).reshape((32, 12)),
    np.frombuffer(
        bytes.fromhex(
            "c80660bdcb9959bd814cefbd9ed5fabd5ecfcfbed51d7fbeb37ebf3c6172febb52e2f43ca07026beed2c12be6a2424be"
        ),
        "<f4",
    ).reshape((12,)),
]


TWIN_MEAN = np.frombuffer(
    bytes.fromhex(
        "0000000000000000000000000000000000000000000000000000000000000000f8da883f5704ae3c4dd5013ea32c223d983d503f6ec72a3f"
        "05d09e3d1499873e214e673e0c3ba53efb0db63c610c7c3d3674e33caaaa2b3ddf41403db9753a3d0710613f36051b3fe5d05e3ef4cb603f"
        "67fb453fe0eb6f3f3dd749bd2737093d4636f43de6f82c3f0000000000000000000000000000000000000000000000000000000000000000"
        "291b8a3f05d05a3dfad0013ef328223d6f64503fe8d32a3fc5c69e3d638d873e6dc7663ec4d7a53eac13b63ceefb7b3d416de33c66a02b3d"
        "f7de3f3df86c3a3dee5e613fdbc51a3fd3b95f3e11a4603f0aba473f5735703f3dd749bd7ebc6a3d5cf7223e2212863f0000000000000000"
        "000000000000000000000000000000000000000000000000ec7f8b3f9991db3dc7c7013ee72b223db786503f87e02a3f2b979e3d738b873e"
        "664d663e485ba63ec711b63c00e87b3dab69e33c2e942b3de1343f3d945f3a3ddb66613f62b91a3f6023603eca84603fbf87493fdf1d703f"
        "3dd749bd7186a53d7612503ec8f1bb3f00000000000000000000000000000000000000000000000000000000000000003f428b3f31fb3c3e"
        "7cb3013ecf1f223d5959503f29c62a3f6c7a9e3d23d6873ec949653eab37a63e2502b63cd9b77b3dd054e33cf3712b3d39b43e3d9c3b3a3d"
        "aa4f603f0dae1b3f8ad55d3e4eb7603f7623493fc7786e3f3dd749bdff19e53d3a25893e43e9f73f"
    ),
    "<f4",
).reshape((4, 34))
TWIN_STD = np.frombuffer(
    bytes.fromhex(
        "c6ca633feb8ef53e9a99193ed45e413f0dd39c3e8d105c3e2a17d83e634a1e3f73a0623f9a99193e7a3cca3e5cdc553e79a11d3f68bef83e"
        "17ddb63e5dedb73ebd23ad3e6202ee3e9a99193ecb64793ea205273ea8f9863eb322243e34c8523ed604033f0a4cde3eaec3bf3eb217903e"
        "b1b22e3f79977c3f8d4c393f9f41383e3ceda53e0139143fa81ea63f9f982c3f597b5a3e4ab49f3fa89a013fc7f1d03eb7f6313f3008923f"
        "a9e1483fae09553eca1cb53e096c3b3ea664f23e1c81c53e4e12a23e42417b3ee2326f3e87b5bd3e9a99193e4beb523e9a99193ed70d5e3e"
        "9a99193e9e67303e2489e33e01a4ba3e5f56a73e6113883e17870d3f452c723f8d4c393f83026e3ed24bbb3e2c2c443f7c28de3f8b18613f"
        "91579b3e263cea3f7a423e3fa0ff1a3f16d4793f31f2d53f102b3b3f1a0a943ebe51a53e55632a3eb573d33eb114ad3e41ce933e440a413e"
        "f5d0383e5fb9a73e9a99193e541a3c3e9a99193e6462433e9a99193ec9941c3e3519c73e05d09e3ed506933e58f07b3e046af93e2fce673f"
        "8d4c393f5b8d8b3e5304ce3e99e86c3fae700b4085798b3fd5eecb3e345721409d15833f16194d3f1f0fa23f705a0a4072ad2f3f59c9bc3e"
        "1837913e9a99193e7760c13eb2819a3e2a8e823e20f41d3e9a99193e061f983e9a99193e7023243e9a99193ee0052a3e9a99193e9a99193e"
        "6cdbaa3e026a863efc3f7d3e84bf603eb241e03eb2075c3f8d4c393f1762a13ea0bce23e9e757f3f"
    ),
    "<f4",
).reshape((4, 34))
TWIN_WEIGHTS = [
    np.frombuffer(
        bytes.fromhex(
            "fde98d3ca39abd3d90c21ababc9a36be2cf6523eb8b5e1bd6e59763e796b1fbefa42a73eca2d73beb7a9a43db211203ef8031f3eba8280bb"
            "2786dcbd37163e3eda43b53e10f707be84afde3ec7e1d93e8b91873d161cbd3d92069f3e101999bcbe8aa93c8794f73dd9bdeb3d51941cbe"
            "1e2c083f1a3913be2c68be3d49ca383d214cb93c682bc1bd2bf9ca3bc549d33d6a7213bdd17b9ebdbb035a3ef56167bd79caa2be1692f5bc"
            "03ea13bfd3b515bf52b21f3ec39c3ebedf9aaabd7aadd53d533a15bf9e6235beb544a73e4e625c3f6f9e2dbe19b867bb3dce053e60b5513e"
            "f0dbbe3db44a1ebe2b0112bf09570d3e85c89cbe06bb423c573d373e4ed2bebc4393d93d095b4f3e70d9a5bec259883c2d9a19bdff6a9dbe"
            "b6ad3e3e2a06783daf7c453e2570993e7a98323d41017d3e0626a5bcffbd49bdbafc9b3d1fa11dbe2de2f23cedcd0fbea85381be3927a73d"
            "3c5a983c97c40abddcc9133e89881d3c77e1f6bd67ef4b3dcee0d6bdf8ef4fbc6ed1fabb5ea738bd229c94bd987072bdd5852fbd15758d3b"
            "df71703c08ffebbdda70cd3d69730e3efb5f1abe298f0a3e594c06beb8b23d3d248253bd5080c33e04ea093ee2f86c3e45b675be970b7fbd"
            "9700213ef962c33c6155993d4784c5bd3be362be5404103e9046593d1591a83cb9f0cebd32b4cf3e45f857be9abdc23e857f6cbe0fc70dbe"
            "068d2a3edf7936be40706c3e7bfc85bea8d20cbe1b4f22bd9b3c413dee40d7bdd0d4fcbca885b23e13e090bd436564bebaa1eb3e6aa10ebf"
            "39a0873d653401be7ed1d3bd0940133e19c0263d3c81083ebc233fbd4844ebbbe9e9643ed8e70dbe8010123e8a5c953d706e0a3eb912e9bd"
            "4e3534be17822ebc6b34c03d514f3abefcb43e3ed4025a3ecf322d3e3217813e6f53a33ea47507beca557c3cc3738dbce53c893e6b16453e"
            "ae9c493edc369bbd9db670bd74db613d5f17ff3c6bef093feb51463e8d21fbbd4cff413e9aa8e6bcab1bc7bdf84759bef1e4e03d5f20cabe"
            "487e0f3f39c5433e4a65f7be299cc93c0f83a4bd367708bfddd240bf4cf22d3e95a121be1de0bebd91ad863e6400183fcf353bbe29f9b1be"
            "ddf420bf74404ebec9fed7be846d7ebe754893be425f5dbc46668ebb0453643e9335113e48f0963d1ca4b8be23046dbcae27b4bde4cf393d"
            "4763babeb82b6a3e22b263bec621f0bd351df83d7c0720bfdfceec3e5a3e8bbe2e41083dfa96b9bd3bcc35bf5f3ca4bc6a2a8f3de52cd8bd"
            "2c073ebf41c5f6bd27d233bc8261f73e60082cbf818c2abd79d5ce3d09545fbdcb9609be52eda6bd5595e63d5fc8a4bf5916b83e27fa35bf"
            "87b7873d3277c4bb2517acbe10e2d63d7ff1bbbc1ec0b43dcaae3d3d2d5938bf3ce8813d8add30bdd122853e03ba6bbcf88f923ebdcaa43c"
            "5573c03e64afa03e49f8bb3c350f25bd1797f4bd97a535bb6e6023bdcddf67be9b547ebd83cbe13a314c493dfeadafbd168fcc39ccf2163e"
            "2c93063d834b8cbc353dacbd81c19d3c0dc18cbdfef64e3e7a4b3abee5a915be3c0fe9beedd8fb3b90a71e3d0870243de58bb8bd9d68e2be"
            "89ff123f1f0ee2beec57b73dd1427e3c988975befd580e3fa376453e554f903e2598bbbced8883bbc71cd2becd2dd1bb7d78e23dba11fbbe"
            "0e1a8abf7776403f2e1c983efc51b1bee4f29e3de56318bfe1961ebd3c0c023e8dce2dbc1ff0783d1a30f03d129749bec0c56ebd49a8323e"
            "427a15bd35e786bda8174d3df9072fbea409e73dc8a6c93cc852b5bc68f1d23c2af5e4bd2f2ec5bd793f563c627379bb35f4c03ebd9048bf"
            "fe2aa2bc5128b13d4583b5becb5418bff1c4b2bd961585be86482abed31b073e5e4eaa3e3772ea3dfbd64a3faed18e3e3bdd9e3ef695acbd"
            "1d2c06be278633beb9018e3d361f04be3d0746bf1978933ef114cf3ceccb3bbc229a933e348847be2408ab3e82ec503d615e0d3ead1ef5bd"
            "719b17bd06673abc0df414bef7d4923d1f043dbef76563be6f5936bef8d4a63ca2321fbe3f0934bedeffaebee750273edaa2a7bd6909103e"
            "d7189dbd4c00ba3ec9616bbde6367f3bcba773bcf21db2bee9ace4be2d6c033e25ec97be30a6c1befd80b3be2c443fbe33a5eb3dbb82ccbd"
            "beb102bf17af42bef3222e3d63cc013e352d47bd6d24763e8230bd3e6f7881bd780d84be53db60be66ba48bec83a773eec9a67bea08846be"
            "2ce222bd0c44b23c3f01bc3df4ea63bea75b523e6df96fbef2aa70bd9505da3dcab42e3dbc5770bdbcb0d4bd81b80fbe0e57b7be4b57f4be"
            "ff2669be90ab3c3d68a17e3dab8ebcbd081b94bda3ce553ec524d73d3f638bbef655a03cd7a396be7896bebc5e67233da8190c3d2cf9fb3d"
            "277575bc62d660be00b5913c6009e33dff3ac0bd114fee3cb747283e57ea143e9fdfa0bd9650263c1907803e693e743d92323c3d9068c9bd"
            "0c738e3e92f211bf0086a6bdaaabe2bdc13f2d3ebbdaacbebbf7563e05dfcfbd0c42d7bbe5f615bef34347bfc8a115bc745608bfb1fe7b3d"
            "0bed123ef17f3d3b0e35bf3d0d2bc5be55c7593db8471e3e9f9d34bd7df91f3df006fc3dc995bb3dae4408be7dcfe53dcce1dcbafaebdcbd"
            "ff94fb3b16f72fbe2db8adbe12237fbbdf91223dff08413ef8ce44be07b2ab3d51f95abdfba5b03bca04a6ba77a6833ec921963e2697d9bd"
            "ac24bfbdbe93e3bde9c4883e540136bdeeee193ee69ac03ef254ec3dc88e0bbf0a9822bed24be93b05f5a73d8ba45abececfc4bdf191cf3d"
            "bef94f3d41b7943e5e9db63d3cf7bebec1959d3efc3d463c9d93f1be8116b13e515f293e0fe8ebbedf79db3c14f966be46836a3c0b1bc33e"
            "177f4cbe5d38093e7085323ee25a82bdd1343c3ebebf0bbf8212ebbb8b96dabd18b8ffbe879add3c4ef1d83d35ba703bebab963c2dcf2c3e"
            "b1b574bdf492c0bd9ed30ebe3a7fe93d6681a53de683e3bd3990b23d6293663dc7b700be2438d93d8a914abe3d4e423ee138d0bd74516e3d"
            "e28523bec79679be25db38bdb487f23d70a640bde894b3bdd8f024bd8e391abb85869ebdf531d53d896ab0bd01e023bdf2c4b63d08da633e"
            "45bc3ebd8376a83d2c6d3bbd68cd2e3d8a82d23d36cd0b3e7770d43d544e98be55bd34be21a0febc3bad343efa50c13d923582bdb8c771be"
            "8adaa4bd8ffb72bde86935be723eb3bd6ad2cebcb70eb93d800d603ef7b4723d9135db3defcf1fbe967809bc9c645bbce76edc3dc42988bd"
            "e3ad30bd4bff0bbef092993dbf86cc3ca888c2be84bf283dc9a32d3e1217a63d575caf3d00119cbe902b00beb3aeb43d39d305be4d36463e"
            "c5c7e13d1ee4f0be9d69a93c0a9d663dbe8853bd736ae53d94f64d3ddbcd15bc4fa58c3ee165f1bea75c7abe940e21be62441cbed0363bbd"
            "750b103bcef7ed3e2aef0fbe9b31c63df180da3e529226bda99935beadb6dc3dbddbedbe7e2a86be3c8d0fbb39c38e3d2dbd403d40fde83d"
            "d6de14beedb57b3ed0eba93e208c133d5ad427bda498e83cdb4f533ec66398bd8aae0fbdc73dd2bdf23a803e718696bd434aca3e712378bd"
            "1764083cb6c27f3caf9efd3a906e03be99c445bde8b006be1183103e4f7c25bcf8426dbede1dc93d4527ccbefa8579be841a59be0ee618bf"
            "f9bc06bee506e13db549b3be8152983e3c83f73d45c187be1cf8b93ee1cd7f3e6e7c193efb8964beb5f0873e7b6e19bfedd93d3db38f7a3e"
            "9960693e19434a3d2c8cf33d01ccc33dadb284beabd7dabd467d3ebceacfb33c27832bbec542ca3ced9b5cbe523b3ebe1f3bc63bc1f24d3d"
            "a9a9e0bdbd3e5abe3957683d399fad3d4124ab3c8ab148be13fa9fbec4223e3e"
        ),
        "<f4",
    ).reshape((34, 20)),
    np.frombuffer(
        bytes.fromhex(
            "1e1d1e3ee673c1bebb18893d57dddd3b0011093ec997f6bed3663b3eb7ce9bbdfd11c03d0c8a7c3b22b8e93ec9bcd43d00f78a3e9e8ffd3d"
            "13e6e53c3421573e716d76bebf2cbb3ee606acbbb0a9183e"
        ),
        "<f4",
    ).reshape((20,)),
    np.frombuffer(
        bytes.fromhex(
            "39a3213d42eae8bdfaea71be1ef35e3e3141f63d3dc7e63d97de003eccf13bbebdac8d3de1fc8abe7cd928be81d7b7bc2df7963eeb7b2bbe"
            "91824fbe310119bedddbad3bf898ddbd13e6d9bd418590bec52ce0bd4573ab3c6659b2bdab3774bd0c72633e9421063ffdf2e13dbe86c9bc"
            "681445bd509d8cbe473c95bdc323043e75a921bf2c5f38be34122a3edd90cb3ef18a48bd43cd32bdb09a8f3d6a118ebe4960643db82344be"
            "8b25e03e5323e03e5bda0dbe248001bd934506bea84fe03df9c6bb3b8ff6dcbe57db70be835c52bfc70c443eccca5dbc80438f3d653839be"
            "2278043e7b6647bf71f1853df27e533e07e6a6bee9de8e3d9d1e233e1fcfab3e7d4eed3da8c7373dbdfd5abe6978e9bee487ecbd138d2a3d"
            "d6291f3d92341dbe2077cbbe6d0f073e1bc0063c19a8f83d64b127be0fed163ef11a48beb7f2d1bdce6f3bbf2713463d2fee80beb540483e"
            "622369bd2f0a4d3c5f0029befd1a8dbd4b1e873d9209fe3df6a6693ed4492bbe5fdb2ebf58177d3ef43d84bdc07ab4bb7698633eaecb15be"
            "ddb0b43c856ab2be6ff1b0bcc2e5773daec0a63e2754ab3d1e55293e26cc123de18a7f3d15698e3d9b77103e310057be1d7e2ebe1d7c673e"
            "312045be0fae1cbee718143eefb034bf7b83b6bdeeacb23c5883213d8e61673d8b1a243d468ce2bc7451473df6fc353e809a793ddbdeab3d"
            "2f662dbef4a5033ea95ae9be373688bd3525c33d45b8503d8d508abd31b92c3e7ee9043ec7fdb63dda877b3d0587db3d49e4ac3e31bfbf3c"
            "134475bdbe22d2bdec6f7ebef80c80bd9613fcbe0fd4c43d31b25b3dae1ee4bec3de7b3d7e7f28be64e7b03e672bf5bdb5080d3b68fc9abd"
            "e3d057be024730bff3265bbdc6f47d3dcdc622be00d974be455a8cbee01d58bd60cda8be5f8c623e965482bdaece1d3d44e9a03e2ca6cabc"
            "e80293bc94d6473d9a84c1bde6de16beb4bbc43dc129d03e911ed6bc3e08bf3dabe34d3e3ce8d33d21c5f0bd3fb77e3d51c92bbea160b3bc"
            "37dfd6bcaa9ae93e01c2393ad3890b3eef6b74bf0a91aa3dcd2cfc3da44b5fbe17f4263e32bdd5bd094560bc79ed823df73744bc2e95dc3e"
            "560727be23e2443dfdb796be7339bbbc3bae753d65f6aa3d83702bbe6ce90abeed1512bed7893ebeb4aa773df961ca3cdc16de3e10bef43c"
            "4d61ed3d3c953e3e11a8323e30e6a13deaf5fbbc5cc611be5950c43df984083e3e05d63d6b861bbe7d3614bbbc068abddc09aebd62db02be"
            "7b50623d4de5d13df04ee53d2308febd200648bdc13f343eba9ad2bda937063e71714abba661c93d9e5e1ebebcd222bd409f633b9bc6c63b"
            "ed027c3e3c81273d85a1b0bd0f268ebe652713be55e4d0bcaeb452bc4cc4bdbeba16a3be3f54cabe3866943d6e2d80bf3703e0bdf3f1803c"
            "782be6be62a631beaeed003d107a8c3e3c259cbc0ba713bc956e933def8fc2be62bd53bd1af576bdca70e2bde94c373df50186bda5a845bd"
            "2c3befbe2dc7aebb3ff2a7bdf262c03e9caa193da299b1be202d38be4b46253ea9e0f0bee1cf38bdd60ed0bd29bab9bd0952763e55fd303d"
            "5966ba3c4302783e9fd20c3eec0a813ed546ddbeda4193bdbe4d173e3eb117be77acb3bc936091be505c0fbe3079c43db2ef4a3cdaf89abd"
            "23e0dc3d8aeb003d4e458abdb926f03cd4ea4bbdd174513e32ca05bcce3c9ebd10e3d03c62b1113db36e203df734653d9ce58dbd0fc38fbe"
            "1467cbbd4dee5bbd538592bd30ba293c912a573c979cb7bdbae4a0bd44d6093ed523fc3cbb4668beb6d629bdf1759a3c00acfa3dcbf8053d"
            "150364be5864f4bd0a7c35be3f4a39be2b7beebe4f8005bfe1610fba6a4bafbebee283bee3ec43be5ce4b63c327cbfbd332ce93a4a3780ba"
            "1aefc2bc5d8eafbd96fab0be10d315bf35a569bd194a0dbe1bf980be9f52f8be39d8773df8ca87bf3edd0ebe94b0efbd6a4877be932708be"
            "25f9473dd672803ccb8b13bfd68190bdd28a6f3e279408bebac182bd949b813cfddbfebd3574953ddc7433bf260cdebcf932713de86dd1bc"
            "c7e1c0bdab395c3da6eb48bdf31593bed67c02bea3e7f23d658113be56d3e1bc48e6413d365605be922da23dc47032bed228043e9187c03d"
            "a9e42dbe3477423c415c8abe1d1adabc826fd43dfead373d643604be482b0c3ed230a33cd4d6a43dd5a7f1bcc64925bd930f8dbe0d0829be"
            "3b55a9bdd9e5853d420dba3df3704dbe0e6650bec179153ed65a983dc640d0bc93ac7e3d3ae3de3a576ae7bb1e13b63d6afd573e99150e3e"
            "8f639abd1c5c823d4f6deabd00c4893c476be83d97e5453c048e623d5635e33dfae50bbda6660cbe4651cd3d90199a3da43937bece46213d"
            "d0f38c3d7227873c4eeba8bdebb6c5bea129803dffa3373cbd2de1bdde4c41bde50988bd7a3597bd85734a3d67d26d3dfa6525be378e58bd"
            "6eede0bb1511913d8ff9613eb4753bbed9c26cbea8811e3e767e06bdc1034c3c4e66aabe1d9039be1415743e683ce93ccf1efabd082d8c3c"
            "6479b93dbc0418bd62cce2bc292d793e2e13c03b662116be8b1444bd21b8543df968a83e41594f3db44caabda45cedbd4a7ed7bd7704013c"
            "abbe14bd02c3113e11808fbe0a6652bd804d3b3e363586bee4977cbb3c586ebe678388bdb7a799be4a693bbd48db51bed3ec06becc04403d"
            "3aac733e191a85be9b77263ec21b273e5d557ebe95ab6e3d222f553efde2b7beb19119be3096623d5d8d183e3e70523bdceb90bd0d882c3e"
            "928b5abea66198be38bc2f3d3c44f43daba1b9bd1722013ebedd363ed456d83d9e16733ef9809e3c7bef8cbe69dcc7bdd21e2c3dca115bbe"
            "9fc4c1bd5af65b3e9f47473d12fc10be4a79b8bc473798bcbd95e4bc3c4ecd3d107f87bdab1994bec1e9c53cf229453e571b4cbea177c73d"
            "82c9f03da5b48b3e514429be63e9a5bc3566a3be9db691bcad71883e014532bee9139ebdc290973c604501be69a6adbd3bac83be16684abf"
            "4939e3bd2960123e528e553d2bc0afbe9a821c3d597680bec007843c7068fc3ddc844dbe396363be10b1cebb7292843b03d15abead6e5c3d"
            "8f0323bd0acf40be73309dbdd5b86a3de2c3bd3d704b853d9672a6beaf6bea3d037f5dbda17fd5bc5efdd93c2d88eabc81b61bbee283e83c"
            "06a02d3cbf918c3df224cb3d1abd86bdb7f119be63fdb4bd36bd68be054e80bd6d078b3ddf86723d2b1f87be2bd68dbbb63e89beb14bb63b"
            "81ab313ca9d963bd00dd213e640bbcbd140e13be2141813d11c2e3bd2f70b9bb54a785be1aa20b3fe0c25dbc51570b3f742a34beaebcb2bd"
            "bd3f213e3b62efbd7b378f3da07b38be012ed6bebd4850be64b2b7bd56e7d43cc25f5fbec61189be9d9662bd98ad4d3d898f7e3efc58fa3d"
            "77ce9bbe8bb87f3ddf09623d23e33cbe7583b7bca519fb3de6234abf63ac413e7fdaaa3e17705e3d56df4ebda98587be88cee1bc44df0ebf"
            "665f53be85823cbe077f44bd2f07a4bc9b3dce3e544718beb7f8fe3d2a0a323dd9ba233bb7aa27bd0fbc2a3e15ce723ee62be03de1e625bd"
            "425a32be6fc808beabb4ebbdeaa10bbc347b173df6afcebdeae1f3bdfe491d3eea2e38bddec159be7fd39bbd744d133de1a38ebe82df103e"
            "a535543e4c7b63bed3c8e53d6f6144be2b35c33c6d4a30bf50eeb0bd6f9df03dc6b46dbe42c8ec3c27d88a3d140de6bcdbe20d3e6910213d"
            "5c148f3d76dc97beaac4f73d96fa54bdf2279dbe3a89543e7e1b323d955ac1be740b16be267bb1bec8570f3da0ab303e6cc61f3d5cc288be"
            "4243b8bd073fc63d3ac76abe7f1076bf624f37bdf8f90d3e3b90a63e74043dbe369d6b3d2ac3cbbd73089f3c9694c1becc102bbeb9fc7cbc"
            "1256b83d0fff0f3ebcf5bc3ed6b0003e4da854becb4b0dbfa8171dbeba89153e4dad3b3efb68edbd206c95be5a6f89bd531a3a3e1f9a2bbd"
            "1beda8be381dacbd859d68be58338c3eb9babdbe4a94923e4511913e0d8ec13c73a9a1bd083bc53d1a60c8bebf424d3dae3fc3bd0f85eb3c"
            "7aa295be274b40be31aa13bf45d39cbcb3325abe5b73473cce2933bea174433eb9213d3e5a3cbabce64892be4131183da97d733dc961183d"
            "5139d2bdefc5a2bdfce56dbe09d495be77c0993e8fd44bbed70e77be995023bed4a6783eb60883bdad0617be2ef0e4bcd03ae53d4724353e"
            "5827193db2f8c43d353f2c3c667183be3cb9333ed2e8e33df59b833ec8687e3dc690edbdb9697d3e0c641cbc068e34be1ee23e3e30faaebd"
            "5ba88fbdf74e70bb8beb06be15ecda3c32fbac3d75a311be953af5bda1be4dbc442c383ee1ae073dc21a023dcde020beb4f6533c8e1facbb"
            "e79277bee54eb7bec7e8443d0972e8bda141bbbbbcb894bebec75f3df16722bf670ec13d6177ce3efa7893beb7ab58bed1ca543da3fb783b"
            "fc2680befa633c3d83948c3d15e8ab3d07e640beaecaa8be17cc89bbf2c124beba2e1ebeab7603be9689a6bec522cabbd58022bed238c0bd"
            "0f11ce3c556313be38ec3bbe4c4a773e1bdbfbbeb23ca6bb773bdd3d09ddadbe86343e3edd07c4be5af7c4bd7ea18b3db30f12be72dd553e"
            "7e2b3abefca904bd37d5143d7bbc08bc90d2113d924b333eafa1a4bc56b7333e8ff3e43d5a5fe3bd395b1c3ddcc8073ee16a1f3e05107d3e"
            "397ba3bd846179bd22633cbe7b6f45be821526bdfbe092bee01623bd4b2f793d03ab053d5f8118befece023e8695d1beb974b23e402142be"
            "afd7643ec7bfb9beab4e863e37a3433ea74e103e776ab7bd32cbcabdd323033db91101be84c492bead9a8c3e30100d3e8b60a83c8f5bf8bd"
            "d0f906bd3b1d233eac610c3d5897df3cd5aa3bbeb76d93bde643093e1aa40f3dd3a20c3ea3d7a93d745826be8d25febd1652eebde48161be"
            "9b598d3ba039bcbcbd3c46bc13220fbcd717f03c335b1bbead2408bd88d7e13d694b2e3d288d43be2c14e33ced9f20bc797603be7b26adbd"
            "fcee05bcfb012ebe26218b3e5990babd9624e3bcf2d111bde12163bd928772bc03f563bdd0d42b3ed1e0353dbbfc1fbe9bb7623cc9b5d23d"
            "ede15abea7c3cebd62e7a6bd3865033d180a05be9f6f45be129c40be6d23da3c3b1d2a3decd3273d7fcc20be4e9dbe3dac9b44beb41a5f3d"
            "5280e5398712043d8fc1ad3d54f8183e7778e1bd6e5ec53edbddb13da508c1bdf2e34b3d79e61c3ebdc8b93d942a903e22adac3d5a58863e"
            "5e4aa93ca0d200bd220ee23e6c4d1d3e56d612bc75a0f43d97d39bbd5734d53ebd835f3d453790beadc2b83d74a40f3e5ea8edbc9ff8a9bd"
            "e1d51f3ee8e736be7d4fb0bd8eee26be7360a43d793a44bd9c9ff63eacd9dbbdae5b85bccdee093d6bd50dbe81763d3ea121353d6534063e"
            "bf7471be3981ffbdf9501fbfed5067be044d1a3dfe707f3cb1068a3ed49f4abef8bc76bef28b303e098f24bd11b0a23ea16f51beb336b43d"
            "7b29613e247a19bde7dd153c6d89003ecdb00dbedc108abd607e8a3e39a5acbd53dbffbe079c73be44d5d63c6d850abe155638be31dda2be"
            "a2dc15bef4491f3c2cff003e1de5c53decdfc93e753fd03ee49ffb3c83b2dfb92468713ea71827be36c834beb62e0a3e3c036cbeefd15cbe"
            "3b324fbef4901e3f700032bd73f431be73f9e5bc48214bbe08c11bbe0911aabd849e933ef000243e2ff5e23d19ae0f3d33dbdbbd190e8bbe"
            "7ff8933d382986bef40edcbd6ff70cbe3b003a3e6009423d5d69a8be2e2fe5be7c0c3a3ea80294be68f5f03d512dc2bdb1ba20bef34fa33d"
            "aab8863edd633f3eb492efbe5d604f3b76bf6c3e43e568be66f2253d3aa14f3d7f594b3e85ad83be70e097bed55dacbd7da483be5c157a3e"
            "d176a5bdadc1313ee422c3bd48bf7abe887e80be3542753d472e8ebe86c257bd4b486f3e5060803e05d2f6be95c004bef2ba3f3ec51e503b"
            "7e6105be5579d1be401314be3e33ab3ed34a543b836f82bd030e223ec74d553c21f8213d94cb66bda06621be9ec7de3da2c4923dda5a06be"
            "c54efe3d454689bd2870e5be281c753b896c433d5ef656be5bef19bdd1c6533e6dbc2f3d72d5033ebbcc993ef0e2e7bdbc69d8beff41b13d"
            "c50dd23df06f9fbd33151e3e9cfea63ca9687f3e59d0573ed3ce003e3c10aebdd7d6213e3a6d8fba08de20beef1de5bd463babbb456d803d"
            "e194f2befe4fc23dad17ec3d7b28693e58e234bef865633db9bc31beb0652bbdb7d91dbe252525bd72af7ebdae61a3bcb03a81be5285103e"
            "fa8c5c3d787296bc934c40beb84b843d70de133e3209533efeee09be64b5053d3bc966be00b2d9bdda13ea3dbf3a40bd7b4c0fbee32154be"
            "57f7a53dca819a3d8823273d05386c3e95d052be6c2bd23e5ea0873dc3040bbdccf4e53db2708ebc82ba0abc80ecacbe53b7bdbc68c3c43d"
            "9cec6e3df02139bd9ab987bd928c7a3e2567bc3cd112653d7529753e02d912bdb6f2d2bed4b7993e355c4dbe55fc4cbd2d7ea0be64bebd3d"
            "adbb043e0996a5be02945ebbec4936beb3d279bd0f97823e6e0947bd4bf8273e37232fbeff098b3e6b9773be6d58ba3c7bf1dcbde9873dbe"
            "413496beff9b94bd189596be833d46be3a35563d1a4a6dbcd45fbf3b718c443da67654bd4b65993e150b2c3ead2c983e9f28cc3d5fcda4be"
            "a4c6e43c77dc49be21008c3e9e5957bc69e2683e515c86bea7c1a8bd3bfbb63b5dc32bbec3628a3ea7659d3eea6a11bf715f083e3ff37d3e"
            "619c6bbe3f1b173cc0d2a8bd0eba48bc07fb3fbe744cb3be5ee501be65e69bbdc5a4da3ddecf513d8a73bb3dc848cbbeb5143cbe7c7d1ebe"
            "e409363e74b7fcbeeef4b2be16e3cdbe21fd403eb3941ebfe6992abd6a07cfbebb3b45beb6b014bea254033e4def8e3e3a64fc3d895a01be"
            "94cfd4bdabace73d437f6abe7a2ba33e1a33cfbc5a1cbb3d50a62e3e1594873c2487b5bee24c68bda97cbdbdad502b3e74c862bdee6408be"
            "74b8903da7ed96be5e49e3be8495a3bd92a948bf77e72d3ed5ba053e08280f3ea15bd53cc136b03e62ffb7bdddaebb3d0a9c3bbe249e863d"
            "634d2e3e0e7544bef22717bdc2c31dbe0380ba3d6904b3bd5e6962be39596abd75333bbd75eff33d5c7737beee5f7d3da07f5dbe1d5fcabc"
            "5c945b3d17a82abd25e1773d6162ae3d9c80c83b517c9e3c92f7febdb78325bedfa4823d8180ab3c357201be223185bd84bcc23d0b3dd53c"
            "bbfe4fbe0abff63d1e75c23d571516bf7a89efbd6400b43d960eb6bdf213a7bd6352f3bd1f7dd83c7c53e7bcdb8524bda629c3be48c39bbe"
            "3912ab3bc62353be28deebbda89b86be14e5eb3de135c1bd8556bd3c53a71cbe235376befdacc3bd21e598be9d851ebf02a81bbdd43135be"
            "2b21d8bdc06480be36ded83d496fa8be858e88be7a4a6ebea772bdbee3b938be19bed6bdf91794bc3033d2be67a822be61229cbcdf72dcbd"
            "6e0931bee58926bd06b11dbe2986843ee91e42bf921e753b234d2a3eb0dcfc3bc1af3d3ef4edcbbdbb5a27be43f00abd685752bd949df3bc"
            "b47aa6bd43d8abbe1e09223ec47d17bf6d972cbcecf0d1bd3825f63d5cf1cb3d401cd9bd5955363e978338be1950043ed1e2f53db808303d"
            "750d9abd9a9686bd76c6053ee55cfabd04fab3bd3f1ca13dde7c74bea49e2abe703a00bee707953c85a4c2bcbd1927be3fefd9bddb0e5b3d"
            "64a795bd4f4d013d029f49bd2a16943c5840d3be7408293dfc90233e5562a53e7b6e1abe96300bbe7f566cbe623f0c3df1f3eebdcdf361be"
            "6306c83dabd2c2bd41d1f23d7fcd2cbe64d2d63df0c0793e946e003ef4eac73d8e9c4abd8ce1183d8ffecbbeba179cbe22325d3e04cc1dbd"
            "d0e9463da3df393e61c582bd5e98a8beec122d3d6da69f3dcc688dbdac03ab3d2d1de93d9143403b674713be5527933c7a836ebd610ac13d"
            "8eadf9bc95492c3e98e7bdbe872a6dbd18d9223eecc4e43b0eab82bebb0a54bc259ab53dd83692bd4f59b5bdabf6c73cb57315be2902783c"
            "8ac665bbb83eb93d649421bd558c643d9eb6bebc4eddebbd6fee173e9635ccbc9f37e2bebad21d3ecbe45a3d4d2af3bd938d80bd980a8dbd"
            "7309db3c96bf07bed0d8c1beb98e95be50df1abceeed50bdab8fd23d85a0203d87006c3d2d0612bee6d1b43df68839bc3aac09be7dbebc3d"
            "4609963ec44d6fbd0e1bc9be9014d93da80251bd92b65abe64c05bbd2dbc383e91f397be595e35bec98b813e45d4913ee5c0b1bc28d30dbd"
            "f522373e02b01bbebcbc2e3c082f9d3c14111bbfc1430a3daa9d24be0182b03d3fa136bddbfa893e53be4dbe517815be5001e43d027261be"
            "d7e1283eab079c3da2e53cbeac8bf03d4003e4bd81398e3e2b50d0be1db56ebedd1c3cbe79c5d4bc375ab6be3420833db4a070be8a790abd"
            "435ae83dde3b54be5b56ca3c05f0bb3d3a290abed13fe6bd54489dbdba4925bebcf5ffbda50f413e4220d23c72f703bf42c9c83d195246bd"
            "0e073abd6622e53ce34555bec1b01abe012a663dd802f63b42ff1dbfe9f7b93d46ec42bdf2ff83bdafcd963d34f69bbccab4d63de17f143e"
            "013646bef129c8bd1399a43d34d63d3c6fd7153dba810fbeceaf0fbe4af1b3bcad98423e95723cba68bd013e28eb0cbe668fa7bd2d178abe"
            "20991ebd208c98bed0588ebc6e21dcb83f8902be6b0b93bcc56a28beda9311bdde14203ec2e119bea327753d8201c2bde6dbb7be3c3a873e"
            "a6ef55be486e7dbd429ef6bd61c5853d3d87d33d9c70113d79fda2be00ce0f3ec4e7113cbdfd97bd882d283e7ffc09beea2300be90239dbb"
            "80ae91bd0dc7d6be3362eebeaa48fcbe36a002be8bde15bd5cf23bbc4e45be3c515790bea0b6833d8eb1893e510300bff11d23bdc83f8ebd"
            "4c9723bf7ccc603ec1a85cbd157bd5bb8e2aecbdecb8e9bed50bb3bd087bcdbed6eba9bdcc18a13dd138123ebbf7923d460d623c1c8b1dbf"
            "e4ed5b3e973039bee4390c3a9147ffbd46a3d3bde92a8d3cb8a9563d1d5b13bd410a64be426d9ebd125e51bd9c44ac3d7827563e6eae27bd"
            "a8fed53c038402beb87af2bd302a7bbd7b352a3ea8047fbd179b523c872f7c3e5b4fc53dfefc3bbee430f93c16ead5be12d6cabd4f6b2dbf"
            "c30cc63d9ad2113ef73c83be018dbfbe9e7e5abe351a303dd0e3b2be23eb6fbebe9c203ee8078e3d02e3453e1deacb3d2731f8be765185be"
            "6dea44bde18ae9bdc760183e1f0365be80ac3b3d75d6083e2a09183dfcb795beb8cb393beb07b53ecb9504be42c187be134941bd7b4b7a3e"
            "18fb9b3eef31a7be1b3b45bd8277d53ca0c631bde8e429be727091bd4a14913e99f721becc841b3e7eebae3d069f573eebfd9dbe446923be"
            "d27a65be6bfd2cbec36faf3e47399f3d71e676bd9f223ebe23ca233ed5272abe9e28b3be3c392ebe2a30c5be0843d43e7552f6be0af99b3e"
            "7269b23efedb8abc27454fbe45ee8b3c9bbd97be45789b3d3a1f81bee56958bec6254abed5098dbe63b105bef48e3dbe7ad4a1be616a0bbe"
            "988319bdc5faec3dafe3a03ea1eed33e840c85be3c22603cefd5d33d9242aa3e1df4873d853f9b3d68e000bfcc7b7bbd26cfba3e6e976f3e"
            "78ecbfbee0798ebdc637c63eb2fd7f3d4c38d7bd01ce363d0e6f40be1825273d2450043e5e04263d0175fc3e186766be007a73bd27976bbe"
            "efd7693e9e674a3ea70a31bcb775563e3f119f3e7bd089bed6f33a3eb0fd4f3ebf63093ed1493f3d21c09abd22948d3e1dfcbdbcba528ebe"
            "8abfd63ceafd63bb6be2513ea984d9bde3fa213e9cc8dcbed09e6abe105c99be74108ebebe651fbf71df3d3e0cd029bdb460b3bd256a96be"
            "6798413ec62c90bea5b80f3def4ec33ccf53bdbe4a4e95beac4fd13cc7ab363eeb8184be4ee133bc442fae3d1393b4bdfc9c4dbd999edabe"
            "a745ed3d649b8dbe53fcb5bea2be95bde9241bbfe0e1903eae2e99befeb9aebdfeeca83dbfb7cdbe97a49dbe7b3808bef827d7befd4e9d3d"
            "ca44513ef33ff1bec13e973e017e30bfd25ec3bcd548dc3c9998b3bc56e4133ee897efbdb47ad9bd711f0e3e31ff71be98b0dd3c3c0fad3d"
            "1ed5a43cb0808dbd961bbd3ee10fe03d5e0f633e6309a03e5ca47dbd0650e03ceeeb253ded601b3d01d766be700e1fbe8b85fc3decb4afbd"
            "3f09ff3db294273d7deb9abeda9bb7bdf49490be467c89be128b573e7ed931bd3094403e3e99bbbd687b853ea253813e6456313db1930dbe"
            "f6a8173eb0f44d3ea5f9dbbef7b232bd91c9053ed6ca66bd4b26593e4241b3bc4824f6bd7d9f58becff372bcf624023beaed543e7208febd"
            "7f85bb3d30f8463e4b038b3e5fc28c3df248a23d92d087bebdf550bc97a71c3d086024bee0ba2c3b2ba8fabd79f153bd6bdd263e4978023e"
            "34e40c3edf75813e74b36dbdbd0d9f3d699b8c3e86c37fbcb71162be9a2c783d7a26183d1c7ae2be672f9f3eb1cdbf3c3b919e3d6912843d"
            "0b1c3dbee8daf43cbbc1433d2de17a3e74040ebe0d111ebf83a8fabdbd4fccbdcc5feebd83620abe877f033de98fc93e482497be69b1fdbd"
            "8688f0beb8e23bbe1e519b3d35afa63d8afd953e38574abd2eab15bec5d8ff3cb4e3663d9f52393e68340bbc02c69e3ddd4d52be51b70b3d"
            "f588853ec6b8413e1ff5683dbc6a3b3adcbf103e278866be90dfa43d9427cebde20adabde2e0a6bde8aff33e989fc43d16f54dbe43cb79be"
            "be65afbd6a2142be8da3d43eb7d5b0be64cd8d3ee25b06be715d84befc5c8dbe3038473de7ce7bbd4a3482beda3508bf86ba593e68be9bbd"
            "937fc2bd11457b3d85ceb9bdb2568a3ef46dfdbd0ea0243e1f4d813ddb33c0bd1051183de38ae3bb40bd32bd39448cbe7522adbd5c9b9abe"
            "04e4df3d2a2af3bcdc6d89be65f2673eb46c9dbe6bf7b83e8033813ee55c31bd8a7d7c3e309fdfbc291308bd6b72483d2f87083e9d1fa13e"
            "0872a63eb6d03ebea3529ebea5198dbe5495613ed3b252be38b4d03df50ebebdeee9e6bc8266aabea3ac82bb32512c3e164a033f5d90de3e"
            "5a3e2bbe3340a13e1c92913e8fc4183e819f3a3ded8615bd1049b2bed4ee4dbeeaf184be5efa863e831313bef41eecbe29d394bd70e793bc"
            "1adb43bc2a60a43d5434123d38da18beaecc5d3b59207ebc5c847bbe224d45be6052a83d800880be3d77943dfda098bef15624be6a9768bd"
            "56c38cbe3e05f5be958b30bdab39ddbdb2c0863e89d6cfbeb8f499be7a1342beaf3a8c3ebb1939bed41823bf1faf4b3d04f1b03d6a139e3d"
            "c42eae3dd58c583e7f0d123e194ffcbe35e9c8be16f590be08c09dbe24e993be0f146e3d9b18683eec3967be5f157bbda11ab4be75a4c8bd"
            "321a48bef48444bee2f2243eaf9ee23ea3ab543ecdc4babd4ea3ae3ef82a983d0c74c8bb54ef00bfa81e713d0135c33dbb6c9bbe85f4253d"
            "d2fa983c3919c3bcbb1296be99ed8bbb074d1bbd9fcb693edab761be0818063b1af016bee3f0b5bcb0feadbb637b4f3ec30edc3d77cc043f"
            "251df33d5e6c373e13de343e499c6f3e791e323e3df9b7bd24c880bec0b451be2cc6bfbd71c1edbd1f2906bce862583e4a669d3d48085c3e"
            "59948b3d166326be249f363ea0ce82be163bfcbe9aaa27bc90839abdcb078e3effc0abbd6945613ee95c89be0c88debd5855fabdd35a4b3e"
            "2e5de4bdc493c4bdf29a14be6f43a5be9c4c263e7c908f3ec51a07bf36e7e3bd20dd97bda0299a3d4ba18cbe42aaf9bc274f71be8b2fe13d"
            "a6c96f3dfc8b0abe7fcb913c9121da3d568f6c3e92d071becf33a2be45b70dbe5d6372bb3b7d2c3da6288d3dbaab303ea09482bebbf8e8bd"
            "cdeaae3cb00d2bbe8cda583d35bf09beab81a7bd9dba48be4118e9bd65c574be6367073e8b541d3cc379893d1eaccbbc4c68103e4992ac3e"
            "d110b63b2c5478bf68d260bece5b483e1c8e95be277988beee6f59be6b94043e0d2d4a3e1e6708bf7e1a96bd216ff7bd89f62bbd9c1d9d3e"
            "5489073e81891c3e53b38fbe3e5e383e5e24623d7666acbc698afbbcc0ac24be59dae5bdbb0ac83d2699d3bd2b3af83e3aaed8bd010bbbbd"
            "70e7213ee91b503e0b361fbe9e8de53d2964643cd0a54ebde344063ee7a99fbec79d883ea8ed99be675e4f3e5a66acbe1591a13c619d27be"
            "808190be9d0a083df6a0bcbebdc7b83ed3fe683e20b4dcbeb1cfee3eb82e773e59cae1bc1e5f4ebd9f68b8bec612a4beae7164bd6dd9d3be"
            "6e288ebecd17abbdc76093bd7b8d963b88b4c03d52092cbf1028c8bd030cbabd30e26d3d7360cbbdb47b96bdb616b8bed03c4c3d0220343b"
            "af2f5dbd0c7273be15efdcbd52db25bc9e568f3d9d1e1d3ef390b63d2a899f3d31043dbe45d0c43e7fe3cabd38d2a83ec86899bbeb8f913e"
            "08e6b43c51cf2dbddbd9c7bef140e5becadd18beecce7ebe71b9703c76e45c3ef2558b3e76761cbf6e3c84bee243f33d76c468bf0dc1663d"
            "4a8937be1586703e6c40a23d555bac3eb3fd85be8a47bcbc1955a0bc4ec7ed3d3848f03cfdb7f3be920531bed1c31ebe2af611bd4ab1cfbd"
            "17701b3e2eb478bef203403eb6f78f3ef2e6c5bdae0b5dbd0856e4bd3998a4bc33a13a3e569db13da0f22cbebfdfb03d4808853dc9204a3e"
            "fefb51bdfa24f93da9ef21bd659798be18a7d7bdd328763d10c0113edcd209bdf074d4bda644c2bc3dc4ad3c2819c6be0449243eaa38533b"
            "69e0263daba2033e96e7a2bcf56f2d3ee57acebd82e65bbd25b6ec3e89dbbfbd1a8eca3d6e950a3d1c5f9a3decae2c3da2a0e3bc4e65523c"
            "713c303db81ad8bde955f3be59bd8bbd3cc2f3bd291209bfe006debde211c0bd1e0413be11af2abee56a183ee365f63dcb1c6cbe6ad9a9bd"
            "2c9f06be0739123d2f9396be0528233dced697bc5bbe623cb1bf09be1bf229beca0afbbed0291ebd68328fbeed91843e4a4126bfea27acbd"
            "f6651b3977c409bea43285bd35fe72bed402793d1d7f523e127cb23d0dc1bebe8a835e3d7e56063e5e14143ecf6ccbbe0ee05dbe8878223e"
            "528a133d93def23d76a861be08b0753d62fea13d0d1f663e69b3aa3d16ebdc3d97de163d077374bdb421693cf75de4bd46ad20bf41b185bd"
            "96d08fbe2556a1bd506874bd952d99bdd0301b3d8f610dbcc39562be4f24963d52dd9ebe4c8879bbdf8564be40e9f1bd1d2d0abf0bff4ebd"
            "4d067fbe58046a3c0280ddbd003c7ebdba4b3ebe538b39bf0559debcbb7630be1a4440bc7ef548be7887113d0322babd463daa3d68e47dbb"
            "ba02b43ea7b2343ec755babe2923ba3ccfd1033e213543be028324be026d0ebe218cd2bc8057423e2e4101beb98a42bfcd64cdbdb1b59e3e"
            "ef0e583ed419353e3b7d65bd0c3b493e8b5e35bf9de5833a5e9913bdcef423bdfb7f0e3e8ae4393e8fc86bbe32d2af3d6cbbc5bb42020dbc"
            "3fb7a5be26dc953d8d89fcbc6f2c33bd74d400bf227015bef59c973dfcb00d3d7357ff3db1e1a83d4a56143dc4050fbe5eb9233d88268e3d"
            "4d76093eae04003d1faa24bf41f1eb3df2f13f3ec44507be4bb041bef2efc5bd33a040becd8b42be8a9936bf5e28abbdf1ff00be24c6513d"
            "fe2d89bc85846ebd09f78e3dda5aef3cd4abdf3dad8a773d9b402fbee82795bd82e9ae3e912ebbbddcdc2dbfc712c03d8d16bfbe64ac52be"
            "21add53d2a9fd23d6048a2bea26ac33d6587c53ddafe353efc68433e067cb3bdbb7d873cbea7e3bd7c0480be472b3cbe039383be988d8cbe"
            "da43f9bd9bbd1b3e53fc12be4659293ec03c5bbdab051f3e4882593e0fa723bf5ad49f3c2e859c3cfd01c7bec7bb5c3e662a0dbebb7c1fbf"
            "48dce9beb7b315bd6c7f34be73db0b3e024ee9be144606ba7dea08be4510313e9e2064bd496487be55a430bdff61b7be66967ebec1192f3e"
            "b01fa43e4bc2f4bdc7d81fbce0f7283e4832623d632fc9bdb97fa63dfbce19bd434de6bda1f480be4669c8bd4b92e03d6b0f2c3dc001173e"
            "59e0cdbe855d163eaf6910bebd9788bd110e6d3df976363d444cddbc13b90a3edcc6bcbe8f2e60bcf466aabcce16803d4197be3d8368c0bc"
            "85d2c8bde39e143d0116d13db75e19be53d0193eaee1a7be8d59a33b5e628dbe2e7a1b3d67c487be34bdf5bd266425be05acd33d03ded7bd"
            "c8f2ba3d33fdcb3d6e84943da55119be2b868abe9ea0023ec05dacbecd85083ee4a97ebe0db255bbf3670ebd2dd7623ccdf2913e67ebcf3c"
            "a46e15bee3f691bdd95092bdf2f2acbe531ca8bcc16a303e7ff2f23cecf823bc5bab79bd8ed71bbee4c00cbe3e401abe93845ebefac207bd"
            "c0f610be1063eebe58f5e43c128660bc8d0ad03e0d86e8bced9e5dbd7a7ec53c5203e6be8a8a85bef273cebd1c73103c41c2febb44c622bf"
            "da5e9a3de84f1dbe135eeebdeda2f7bdbac3963e788ce93da5e624beaa2468bf992db13ed34a40bd901d1bbec0193a3d990b27bde8a3f3bd"
            "dea244be48e6fabd3a2495bdc52851bebd2cca3dbf07d9bd3813433e023002bde938963d9943783d14a929be0873083e7e6e1c3e02291cbe"
            "b5a851be5c9c623b7fee573eb3f6d7bd58d2b03c851b8abcc1198cbdab5041bfa1f0183ef1ca1d3eb2f866be4331babe593d89be24c1953e"
            "7b18c7be50a240be3f459d3ef82991bd5fd1debdd2b69dbd37f0fdbe128b01bfd8ff50be3c9daf3e73b5003e86def0bb7d46173e32b926be"
            "b8a9643e913d20be043b053eba66bd3ea4f3773d12cce83c1110a2beb797ea3d0f53563a2b9903be9eee713da7a22ebe4f03353975742a3e"
            "96abbc3a7e425e3c6a6b71bedabaae3def306dbe4f8c073edb884fbe531342be0a656cbe47a8adbea513c83ed13eba3d9ad561bea7c43cbf"
            "5ff4203d08bd11bc2ebda1bdb2b9f3bdcd1747bf8abc733e1a02dabe97d47e3e1414e63ee7dbebbe6a7d5ebe7f339abdd5e00cbfd0b72d3e"
            "b2289ebea4081ebe71eeedbdf39831bb4e49503ea44c81becfc894beda1affbda639a23eff92603e4885bd3dbbbfe73ed105f4bd825219bd"
            "c343853ec4c1933ed6bef53d38afd1bdfde05cbe066aea3eca65b33e3738c43e099201be18d9603ee82e293f187b193e0df7a9bc502ec1bc"
            "fb4c46be52f965be8aca83bb7cef90bddf09423f63d948bd7daeaabe6f76863bf15ba63eab1dd93d1d4b443dc9b80e3e0c8cee3e765889ba"
            "3368b4bbfc941b3f284a7b3ba7a63bbef94f91be80c7d83cceaf963eaea1fb3da8a6823ee60b3c3ea8b35f3ea3e8cdbe89ed2f3ec780433c"
            "95ff42be8361d7be8a86d03de77bc3befb9ca23ee7818ebdd327c8bca511dabba1bd7f3d1c24453ddba325be2dd171bf44bb5bbe7d12eebd"
            "8b30b23ddb14113eee38ccbdf6948fbd31b21e3d333a5cbe5593e53d047fd8bdaead8a3e4b73acbe4077b9be7c6eb63d958c16bf6295893b"
            "5d75f8be9ee738beacbb7a3ed94b543d580336bee32b17bfe5f8b0bef17b743dbb56e83d4a0683bed0d22fbe6fae11bfee973a3eae46b7bd"
            "4e3f563e45ef7ebe2f5c8f3eda7f2cbe38066d3d0e5132befb339e3e6050a03ceb38643dde6e343db73ec13d53bca33e799a5c3e641fdc3d"
            "3c0a31be0a70c5bd6bdbcfbe7009a33e7cd410bf8544a2bd094f473ebd762dbe07962cbc1a5a0fbdcc013dbe4c8c78bec652febe0dc40ebf"
            "bf08223e9fc313be264ae53d52b98ebce9ec313e423c903dd432733db600453e1a090ebee140933d38c2d5beef42133f3a9578bc12c574be"
            "1520813e71eaacbef3d38abee8f3abbebdb4553e472c403eda47283ea60c9d3d8628cebc082a36be9253923e3b22d3bebd11523e6fe01bbe"
            "213d653e583a16be472505bf2d22093d9298ee3dcebd083ec855bfbdaaa72ebd7ed8dc3d7a45afbb8023f8bd9b234dbe3b18f43ed421c6bd"
            "328353be465c183e9a0a17be0b684bbe893dc13e93f6b53ecea5683ec2b7973e07ee81be961289be98a6993dddbe593e1edbe2bdcbfa45bf"
            "092291bf6eebcd3d5c0ecabee157943e810e113e47e6273e3b8e103e2958afbe86b1cabe02e87fbe6bf98b3ef18d3f3efdded9bb3febb4bd"
            "49c0aa3c5af323bcecafcc3dde6eedbe8f0153be039e563e10e1e3bdadec28bcddb2893e9c360a3e493cbc3edc3ad23d6224eebd202c41bd"
            "9bb6b5beb0ee2fbe80281dbded9bc7bde7524e3ecb188cbdfe1525bc2858a4bd9cf787bddc3c37bee934b63ea04310bf1e843b3e761532bd"
            "5604ecbd3f323fbe4519253ec7af753b836d69bec7b945bf05856b3e6dd33a3ed29c803d63fbba3dbe2a22be64f884be6db674be0ddff53d"
            "39b0c5bef705333c92beb23dc4ccbf3c5750743d92caadbc57bc07bee9bf02bf98a164bd1219433d2523073e1de5b13d095713bfb3a9073e"
            "cf4e8abed4795cbdc21179befc907cbef603ae3c94aa51bee1e5a53d7fe5693dc2596a3b7ba49ebcfc2319bef9defebdf489a43d303b16be"
            "f128213eb1f69fbec506a8bd4d08813e2b19913d7996223ea7ef643eeaeceebd669013bd574fd2bc3506403ece51a13e3f65a6bd0eadb0be"
            "5e2281be4e7aac3e74673abed29590bec1ce0abe5e131abe61ee07bf25b099be9a965dbe88b266be834784be784e00bec7ea2cbd0dadbcbd"
            "924ea9becf9a1cbf5368a53e041af6bc5058ab3da37b6c3d0755eebe02a4643d99935f3e8e2dd43d9016a5beee7f133e1683693e240594be"
            "6c24df3d96f4e1be99ce5fbb691ca1be2548f6bc94e263bd2a3957be7140513e126013bf53ae13becaf48ebe2b8cbfbe0314a2bd3b09a6be"
            "a355cabdf59bdbbef88c3a3eb56b1c3ea960033e5984223d7d6214bd46fdb2be8b8e033eaf86e23dece831bc3917a33e966a26bdb2f102be"
            "a2b8ea3dc09fe2b98b1e03be5190d73ec0c6bd3e6a22203c922989bee35b03bf127ac2be1a0cadbe8e8b35be7908ad3c45f3a8befb6f28be"
            "b17504bfbda6f03d8e3f0abffd204fbd831e4c3efe2d173eb306fb3d2d4c39be3bd3d33e05ca213eadaaef3d36a21c3e1d48b7bea5c1773b"
            "d220a1be5473debe3ebb71bef3d30abcc3e24abef805353e9e30bdbdbf14a23d5198063e16ef5b3cd7c0ab3e86a4f1be0f5795bde0b89d3e"
            "53174bbee2f1c33d9da6f5bda861dfbd0c932dbe05760b3e69245ebe945a0e3e789a01be3f7d14bee28a013d7da210bf986edc3d8300663c"
            "298d90beb7c499beb30832be50a48a3df88763bd83632a3dcbb59abe3f22f93ce4826dbd3992463d92cd85bf608b403e2365623e21ec86bd"
            "e74dafbd15a5a3bd53fcf23c5cf1fd3df0aa2e3ef61932be8542ff3c75afc03e9457413d1d6feebd36b8cbbc10eddfbd968a91bea32e5f3d"
            "835aa53d00e00dbefdbe11bf6f7054bd6c142fbd3e59cabd96510a3dbb85933e759ef9bd0f47a1bed8d8d0bea448873d3944abbe7e4718bf"
            "fe950cbf18397fbe23165f3e1a2908bfd0c335be278e19be0445babd4869b03e970f5c3e891e1b3eac53d5bdc4ef00be3c0431bd389c2c3d"
            "0d81593dde46e2bd8337203ed2e7dd3dc7c60cbe2630e03efefed3beb2d51dbefed6a03ec8f3a13d761460bea1e684bef741b7bea32d31be"
            "210e9a3ee9d3cebef449253f42b7c3be240a2bbc7ffa72be588d0b3d87048ebed0efb6be608a85bd445a1ebe2402ae3ef2f1acbd2ed8f7be"
            "9fe3363eeeec10bda74fd73eb56d3fbee3bacebdce8728bfc76645be46ae7e3daaa78fbeb718a8be64410abe25bf003e4c25963df47db8be"
            "1031543eb4d758bc6e59833d0121ca3eeb471d3c7f48c7bea90e81bc091c173fac4eadbe373b823e10cb7abdad35033fb83a843d53ef32be"
            "e9b2483e1440593e2ae48c3d2225fb3e7847cabd84f3f43d7fa9183e6571993eb8bb89be1d8ca1be0f4358be7b0a7ebe019999be44d691be"
            "bbc61bbebbba183ef2e5a83eeb36e3bcf79413bd3328213ecb68ddbea1b56bbeae221dbec701263e3a798a3da041d93e4c413dbddd10abbe"
            "d3654b3e5ee8b53ead9cb3be27bcf1be54c01fbf5d7603bea75f183e19675f3ea0990e3f847cf1be4b039e3e2ab7d73ec6cb8e3e4169103c"
            "ee4f37bdc837aa3d1419143f216531be56c0ac3cf0bda33eeddca03eacaab33e38c4953ead1cdbbda7a43abe9128aebe27c6ce3dc20f3c3e"
            "45f1f23edb278a3e5a99083edf48fe3d93c2053e36606c3df5f0913d37aeb73e3e81753e5b8698bde27e133d9ce9ae3dbd9eddbe2db281be"
            "09ad483e59dc1c3eadb5fb3da2d32cbe4c6ae23dd33e953ee99e533df332003e2741343ed08cacbec4abadbd1820b43db909cdbd398f9cbd"
            "3e51d1bd84e91abc1b14dc3d1291cb3dfde28e3cb1e4af3e7345ecbd6225c13eeb21523e523d493ffff28d3d606f25be7bba043f7056873e"
            "abbe783e47b57f3c4d266bbe795b66be4dc370beff8cca3e4773d33a3f76163e81b3e63ed75b5f3e2daca4be802114bf783c0e3fd3c10a3c"
            "4805eb3d7b05f6bd6fe8933eee25ae3e7177233c8b8821bf38b3513ef741f73d4a76993a60e0df3e8f99c7be0490e83cb0778b3e1fe2e33e"
            "2b009cbde3b8473e6d68a23e671ff7bd81111b3e4631c3bd44ecd23c245f083eae5454bedffbfcbc5d791e3ee1e3833d2eb6db3d6c63653e"
            "20d071bd2a7d853e5b831cbf08e66dbd8bb9cdbd8922fbbdffb83abf2d0e703df55900be2f07e5be2a2d963ebcb4683de1ec783d8c77ffbd"
            "f6641a3d437dd63e1cda4bbdfc750bbfa80d9ab9e6a02abe04ed39bfd925d4bee7642d3d043c173e3e11c8be4928293ec799a03e16ce85bd"
            "5f833bbfa1a98ebd1639f4bd8a5606bd78d961bea4df34be7e175abd00d32c3efe531ebde04ac33d757b34bef540a33c69ff34bff7b8febd"
            "35a54c3dd76cd9bdaa052fbeb0fdaabd63f4063dbb5018bde220a9bd1d11c83e3ea1f23d18eb5abea43191bc0dd6253d4b431fbf6da036be"
            "b46c083fad3360be91f5df3d5bcc473e308ca43cf34f3ebec3691b3eb1385f3e5c46d93d784d82be32d55fbe924c71bef249233d460064bd"
            "cb4c6abe5697243d668d49be9fec233efd993fbc0f5c5fbd2194eabd3ed7283e809b86be236657be87d5da3a08a7aabc8d1236bee5fdb13c"
            "4879f6be629fb7bdf87d383e89bd47be2c8a25bfd661203e4b9cb1be62639dbe92e0a33effdf0dbf1a3bc5bd8cfe773df8afd1bdb1bad8be"
            "ecf2083ebcbf44bdf202f6bd2eff24be14fa35bf2b35473ef83b46bdebe38bbe8617b93d4a6760bdb08c1ebef549a1bd110de2bd0460353e"
            "ace0bd3c80361abf0ce3d8bb35d8fdbd1a0eb2becb737abc48899fbe30496dbe1851b03d8581943ed09ff33db40f09bc7f8033bf4aa088be"
            "a2cbd3beb243ea3ea40c50be1d98babe21f8adbba7852ebd385e5bbef7798c3efaa8193e70c4723ec3eec1bd3e260a3d05bc2f3ec0753e3e"
            "a0d109be6d8ca63e3a50c5bdce0a493e6fed303e8db4af3e27eb84bef2814a3de9c3663d2e2ba23e83ce1ebedff19bbeae25ddbd87d5cbbe"
            "a099a9bebe3f103e04eaa8bdf7cd1f3d75b4eabd2e12e73d12a0203e268e12be1e641b3e60638b3e2bc36b3e2c9082be7d7daa3da30811be"
            "d45a53bdfd1c23bf671d023ec9aab5becf450fbe412058be9e75d43d169178bda463ae3e736fa7bd835ef6bd2d3b7cbce469c7bddd8c9f3e"
            "c5bc42beedf7503b05b0e2bd87a1b5bd149b723e24de21bd96158d3df46eefbd7429ab3ebc821f3ce39e52bb0c3a4e3df5d8133ee7cb1abe"
            "1a8d733ed43717be5d1c063e4d2804bddfe246bfaeaeb7be47f888be0762c83d0eec36bce720bcbbc636e13d0478e0bd5532c83e98401d3d"
            "5afcef3d2dd07b3e91ebdebe2b88c6bc194dbbbdff6cfb3d24f839be3950323dfef55abd33835c3eb4fe79be8a05f73c84329e3d4f9065be"
            "88e7de3a23376ebecd0696bb124e1b3dd1fe8bbe0266bebddc3e603e8fb4e13d8a898ebeafe0c9bebc1052bee3e636be2febc4be6b5dfd3d"
            "43209fbe66147fbe9055f03e246fe4bdd3d41d3ee75883bd05313e3e0eb1093d7d22b73e2ecfc0bed6f4f03ee2ab443e8b5d59bef36d5a3d"
            "662695bd172402be8e69903eaa1e213d0ef5c5bef5ac02beda52c0be5040bf3e21041fbe3843d5bd26179a3e3114fbbead9dddbee0be33bb"
            "e4e3723ddfff08bd69b823be822a3a3ef67e343e1e9edebda3b6193fc543153ee88d963e9e752ebe5d4801bef8f3643e635bc83e8c8ec6bd"
            "cff6f7bdd6ef61bc7e2856bde6ca143fa3b2013e331f423b8f5024bebbcb913ecd5c533ec7b401bfa85b80bef82528be217917bf045e66be"
            "487ca2be64169bbedde11dbfe8c8d1becaac293db594da3d422a06bea6164bbfa7b50d3e9ea5033e2189303da58a1fbf12640fbfc70e8dbe"
            "88d188bee99b973d1e72a23e6fae97be1b731ebf3258f1bec9103ebec01448bd4e56c6bdf56d1c3d155d193d3f4b9d3eb6d8f43e5c0746be"
            "af289d3d1102f5bd10826d3d11d328bd25432dbf5cad6c3dd2bbd4bb1f0c6cbecda68a3ec2ff3fbcd939d13e3648d7be279da83e6f686e3e"
            "83b4c0bde35a8bbd575ec6bd5e88423e73e56f3e6dbe3a3ea69438beca4fb2be6b0214be11f09cbefb59cdbcb17e0d3e964fdf3e1d9c663d"
            "5516bcbeb035db3e9e47ba3e4d666e3ecacebc3ed34aa6bd7cf6893c1d11033f7e4e39be07cb76be6bd3ccbd369ca3be5c29f8bd190f9cbe"
            "3ea55e3e36a9963e755c153e1312803ed99dbfbeb84c35bf7d17443e00ac4dbf3f21c83e86fc62bede32a83ee346b23dd1daa23cdcd1483e"
            "b852c93efb70f2b93ff3ddbe0806023f5b9606bf3eb7c0beade8abbd76f60e3ed6b9cfbe749692be7da2953e76363d3e6a4f313e1d605dbd"
            "8f0bc3bde329ebbb635c1a3e9cbc83be565091be4f1c003c9a51e4bd65a8dcbeaee86bbc7cdd84be4c37753e7e43e13e2de43b3e331488be"
            "acae75bd8940823ef801d13cb96a9abe7ef11dbf20fbc03d226dc73ee3faa8bc3ea715bef18026bf6e9ab63eb16e64be24248fbeb07f263e"
            "86aacd3e829533bd5fe818be361502bd11386dbe1f22823e9abcf83df45766bdeaed9aba7d070fbf32a080be505da33e52836bbfcd848ebe"
            "c816263dfde7d0bdfb23c0bd7219d0be74e2aabe3c1089bd1563ba3e9fad91beb60c213ef11ff03c022a32be418549bfea418cbe99796e3e"
            "67b3923ce3478c3e058d0cbf753d843ea6ddb0be7018c73e36c350beb88af6bed8dcf33e06f36e3e8e9014be8d9093bea2a732be32bc7bbe"
            "a6ebeabedce2ee3e65fb7cbebb92febefd78da3da5ba4cbfde48e63dafeb6e3ec13f6f3ecf5663be578c653eabc00fbedf5cb63dc4fc683d"
            "fe9167bde95bc33d2b3e9dbeaeca80bd2d6340bdf4a3dbbed029823ee46782be44f41dbe3d41923d6af7f4be0ca1bcbe38418f3d85659d3e"
            "e235e6bc252fd43ee88a96bea31e2abf6081b4bd9996933d23ff8cbdae4609bcb4643cbf0760763e94e2f5bd8fa7513e66766a3df683efbe"
            "dc8f813ed5f7c8bd26f9d3be62527c3e23c4c23da00fa03edafd13bbde675e3ea90c3abeb10faf3e93ae423e49153cbe355107bea64d863e"
            "cadfc6bebf47d0be8a8fe1bb5bca08bec85a043b577ca0bef3c02cbece7249befd4bcdbe5573b5bd5f9fe13da3f70ebf1f62bdbdd28f90be"
            "21a997be4ee634bed66b2c3e93bd38be9581bcbeb8f189bea7449c3c5d1d7cbec269cdbdd8461bbecb1a013e1043373e5368ac3cea068abf"
            "4e9be8bd6fee183e68ae67bece74013ef7228bbdd2d6debe7531973e570d8a3e2cd086bd54efa4bc6710edbe6896c83d13e97fbeaacfc43e"
            "5d36373d30a848bf24a3c6bd3af38a3d"
        ),
        "<f4",
    ).reshape((80, 48)),
    np.frombuffer(
        bytes.fromhex(
            "9008d3bd2de45f3d84727b3e44df28bc705007bef614f33d9e077abe433fb6bdb658e33e4c3487bdfe84cfbdbcb4d63dc090b73dc1ba173d"
            "776cb13d9b76fe3e3fa1af3c3bc7213d3bf99abc18ebaebeeb3801bdcd23dbbdb884873e9e7370be8726bcbbe97c333dc6c73c3ebd90503e"
            "89966d3e52f852be5503c7be7a409dbd9c55e3be8e59f53d8928653eaaf0cfbe083dbcbe6bee84be402b8abe28747bbeb6ce70be6f8bacbe"
            "25edaabd88f49e3ee4259b3e1c89c1bd0bc0843e9da1a1bd"
        ),
        "<f4",
    ).reshape((48,)),
    np.frombuffer(
        bytes.fromhex(
            "242fe5be6ddcd6be1ca308bec2bd803cd44c96bef318cabe5eb7e43c45557abe70c66e3e63abeb3dd136a4be596fb1beb2683f3d0f02d4be"
            "403485bda98e49be0608adbc39ffa8be13e2c03d4a3b233f063350bef76cffbde8b1fcbef8bbaabe9d5a0cbdcb72a8bec78760beb65bc1be"
            "b212b73cd004703d361c543da7b276bec1f0923d816ca33d82ef8cbe8954593eb88084bb39ccd03d7bc17c3d81f6053c7d984c3efe0306bf"
            "3599a83dd853c93d8aa786bc53b49dbd3a6f34be8e4c30be6471be3dd5d1ad3c9ee922bf2c4958be1c2eee3d92a0703d92a785be40bc333e"
            "d4c75e3c38f9283ebb14fdbec7a12dbed51bc13c5c6abcbee4fc853dc271913d9eb9603c6089d43dfa7ca7bebdd15dbe285c0e3d3b7a173e"
            "97bda4be16cd203de539213eaff2c23d74583d3e071c3dbd2b2c24bebd87a4bed39c94be4bb773bea04bc3bd6fc6a93c88a6c4be173d55bf"
            "326706bd7808d63cdca268be79bd213efa033cbef584973eaa3036be57f67dbe116f823d19310abf774fdbbdb0660a3e17852f3ed781d63d"
            "bc6d64be5a6645be5afd0e3daef9d13d51d5bcbd6bf1cabce89693befd7ad0bdc2b72e3dcca08d3bb80ac1bd20bf48be61ad40bde45b92be"
            "1bf142bd7d27163e700361be27cf4abf8b535d3d18cd83bd30916fbee789863d279dd3be7983cebc63c156bfac7ce2bea424cfbd6790b7be"
            "e7c3a6bd5632663d00beefbcd2bb7abc38fcde3d2e9ff2bed5082abf5a8ec5bec074fdbdf8e036bf3849e33d0d8cecbb68beabbd5515d0be"
            "18e7f5bdf29ff0bdc643813dc09c0e3eb882493cb32a913d3da505bffdc593becc9214bec2d3edbe73c8d53eed1b8ebe0f164ebedcbdf2bd"
            "bc7807bf33e3663dda760a3ea97618bf6ad573be1d929ebc4484be3d84178f3d779da4bd9e1f533bfc1492bd28a6c43d24ee563e3298dabd"
            "18eb42beeb0683bd994aa13db16a2e3dc2e390becd4b983e7372623ec45e67bd781f1b3edf15dabd588de3bdd4cc8b3dd3e542bc47ad6fbd"
            "640ea83ca5c36c3e549638be22ff72bed8e8543c3790ddbcc4f1f0bda723b7be271ec63e5f383e3ca2a5443e59b39f3d7b711d3dd4de08be"
            "08f121bd0ae0a53d62ef32bee209d4bd3c44bdbeb8d9c2bee912f9bcfc0143be91b899bde72b883eeab4c73d3d7586bcc87c3abdc9b5323d"
            "469113be0f4220bf9d9828bc7cec5cbe141884beccfb963d9dee87beab4836bec440dabed3864bbfc2a88bbe8ef483be132e00be50bcb9bd"
            "2f19a13c6f67d4bced4ee3bde39f42bebdea11be7a3ad6bdeac35e3c8324c7bd561cc8be61f1903d0929c6bd990647be37d8cd3d728edabe"
            "7072a1bd57bcf6be9eb548bd27019f3d7e97cabd6ec839bff60a93bb9f76f4bdf10e00bf41246c3c204b81bed6946d3d697a7bbfa9f1d0be"
            "f95b9a3d7045b1be915e0bbcd8aa84bd5f14133e773ead3d54df7b3df08ad33cc40b533a4498f23d35d3dcbe0e06dabdef1782bb5750f6be"
            "a70ba63db7b729be3f7d7bbe9bb16fbde44caabe1c57aebd2416dbbe7eca083d773b80bc700dcabed40ea3bcea84e83c99f0473ebc101e3d"
            "86a8a4bbb639133e3f5efe3ce7bf8f3ec970a3be3667ed3ca2f007bd77c3253e29bb633e92c0153e4ba900bf57fb323e389502bddefa643e"
            "037b89be0c07f5bdb48c523deda3dbbec887e53d37fefbbdf6ff82be6ba496be48c0f0be84cddbbeef50d9bd5bd8ed3d5b902dbf52040abe"
            "69a7033e930aaabda3bfaabe6866553e07da93be7a14a23dfb2440bfbb7ea3be9a8c2cbe496296bec2df5ebe629cce3d9cec65be14173abe"
            "d331d7bc3b84363eaa441bbeead7e0bdf70fe63d7d83b2bdc6f57f3d52974f3e65bd35be8e9aa4be136ca43ee7b530be6001fdbe4f72e1be"
            "74c31d3c4a8dbcbed7f0e43e24702f3c29ae42be705c923ef6cc983d6b3173be7a3c763ecc62b1bd8699193f984ac3bd9f7322bea69ff33e"
            "53d0b13d31f8fcbded4f553df0e3513dd7073bbf4e5c36bdaf7b69bdb460ee3d9bc53bbede061abe58177ebe12f93abff461b43db822a5be"
            "3527a8bd2861003eaef3eabe4a2f343e8dca0fbdd5e1853ddd4b1abf54f84cbd2e6c133e668c0bbed679793e1ec4fd3d85fe89befc9cb73e"
            "d5ed2bbf0a0fe03e485a863d713ff0bee64a33be9190b83dfb9c39bcfd402c3df28d74be3274333d5d11163d2a2fe03d2b4da8bdb674853d"
            "937e8fbeed44e03c2dbef73d54c88abc791cffbdad2ee8bdbdd44bbecd4dd3be858781bd74b3da3b02430dbfb5c2eebcb8b2f8bc399c74bb"
            "e500b3bec7d9c53de8a7d3bec8463cbd3ce098be3da94abf68834cbe570c11bf14c6133b92c8c93c99e2dd3d9d74b03d5198353e8570acbe"
            "d5cf423cc770223e3701f0be080bb13cc9faabbedceab83ce755803d6aaf0d3c5d0ac3bd9f010b3df8a9cfbe3c0d2fbf5d1845be972035bc"
            "a34d133e59f76bbedb88523de0c16dbc7d0c54be4396543e6e17f33be755623d6321413e46d2a9be078978be12a422bef3f252bdccf90b3c"
            "43c7353ef82d3a3eebdd053ad237d0be8c67c2bd043db53cb8c798be8a0988be44e0043e548ca6bed8cad83dcbfb16bf3c78c1be0817a7be"
            "24d60b3ec9e5263ea4b893bd1b47fa3d5b1fb7be2fbc48be8867f3bd40e2a43da7bf35bdbc1737bd3969d6bd2175ae3da8d6adbef88cae3b"
            "48995e3ee6480ebf1accffbd523e283e6b5f213d9f5a6b3d9cd51ebe0690553d0130433e5998103ead7601bf19743d3ec3dddabd0ef343bf"
            "37a2df3d84e45e3ef5e647be8c7a98bec075c7bdd623abbcbe548ebe0a81883db24c9dbd1df2363d5919d93bb60d133e3926533d21d23d3e"
            "31fd933d220ecc3dec600f3ed7f8993ede4a64be353e423e50b1233c5ede2c3e91db023ee4fcdb3d9edf90bea95f2d3d99693c3d7488de3d"
            "24e3ce3d65bb4bbd051f68bd8aa3af3b6ad6ba3dc289203d4a1805be2e0bb0be71dd1cbec5b29bbe69c38cbe5cf1943d249601bfc1f4b13e"
            "9130373e69301fbc85227dbec5f4be3d60c015be450e263e25cf14bef26c65be9e7280bdca4f08bf8c0b1a3d80400d3eaacc9d3d16260d3e"
            "68acf33d12a099bd75809abc0e96aa3dc62de3be34b0213dac824bbe46f3b2bc2574e43dc548083ee5000c3e4ef95b3e220e883e6d750e3e"
            "5a152f3d6729b1bcb9db1f3ec7727fbe0d7857bdbeaaac3dac470bbe35ba043e5792d3bc1e2e923dfcae543eac8291bd40f936be42638c3c"
            "6837813d1eef0b3d95caab3dd958c13d4df434bdaa229bbedcb796be5c31eabec8adcf3e7303acbe9811233e44e9cf3e850048bd6f82a6be"
            "61b6de3c6a795b3e493680bd7b2b62be773be63d4b4d50bdac2c8ebe9fbc07bf9d6a01bea11601bfcb4222be87fc74befcb68fbecb4291be"
            "bc8149bf153ea3bea0f1d93e0197e0be119da6bead0d46be91b9d1beada2b8be2e45b7be663d673eb4a274be2b6fadbe20d745bd631da7bd"
            "5ce8103f0d84bebee4dc9bbe5c8436be1e841dbd8e3f083f749f33be9ed54bbecbbf8a3eceb07fbecab41e3f3d8b5c3f287411bea8fb003e"
            "6b999c3ea273d5bdcce4303dd02216bf1f5f003f8da416bf7e28dc3d4aa4c43ef72f173e3af7b8be800c74bde4b50ebe5ade1c3e0f2587bd"
            "2f3590bea86389beb9bc9e3dfea0f6bd8efbc13eea1bbdbe0d5f5dbeabb227be66d4063eeb13913f3bc134be2f5480bee1b5273ff549eebd"
            "40cb35bd7b31053e9841ecbeff13edbd3d2608be4c1d8bbe1cfb45be177766bea574eabe42d08dbebee692bee866a3bee46958be7c676fbe"
            "2f9545bd6fbb69becb5ba33db6574f3ef69b9abe79588bbe2d085fbea9331bbfbea348be1b0ac03e52a04abea45234bf8cfa07be0d76aa3e"
            "17a4ab3d4d834b3e4625293e352ed0bd3d9996beb65cb8bdb27f28be887763bee55bed3e2996b1bebd63b33be696bfbd7f6bbbbe40fa393e"
            "d6125cbe924b14be13ea213d7647a63db164043e2304853e1e8e273dd5c8a8be74f23d3da2e36b3d54bc57bd3b50183d4fb3c03d12812fbe"
            "679e533eac036a3c3542d9be123116bd60e305be4324e7bc6aea7ebdf5c5e43dc7ea263e2636123e4b4d06bef5133c3ed87dabbc6c15a93d"
            "20c61fbdda5d333e5743a43ebc3e963c6f9764be5892e7bd4fe776be5d29323e7c7b2fbe01bd81bdc18e453e20cf3f3dc31400be2116463d"
            "f51e7bbc5792c3bdd0fc843ee106e53df5eea43dda9d113eb13c4c3e7e92e0be5dbd493da43f903df75049bd92b65ebe0a1b6c3eec0badbd"
            "d637953c99de003ce5e45f3e0d178d3b42424f3ed53a79bdae588e3e3119fe3dd8e92ebe79d6b73e636bf33d7ce570bdf7e16d3e1733f43d"
            "c71d3cbddbaec73d90c7463c5bdd253e5a11f0bde9d71fbd1bb7d63db09622bdf37c503d0df599bdbdcd733cb38f65be81640e3ee9f08fbe"
            "0020523c42c70d3eed719fbdac5ad5be7549133e87a234bd100d01be4395683ef421a5be11ab4f3e6c1368befaf20bbf98b9633c0932d9be"
            "5846c9bbc8ccda3d0575ee3d4b992f3e049c1abed8c285bea192a7beee891abe5147093f82aac1be85ddf9bcf926593ef47b843d0cf798bd"
            "91eae0be0326cf3e466a6e3ec323ab3e8342e2bc86535a3e3b58e9be60fc2abef7ab32bd88b795bee153603e6282413db3e628be470241be"
            "97282dbf3df0b3bd77ddafbc6c7329bff8fb093e63173c3d76963d3e17b9b73db2abadbdbaf22bbef204b43d8ea6b93d1f7102be1a74ad3d"
            "897997bbfcbc0bbfc4597d3c5ccb993da6930fbe6e8dcabdd612dfbd6dd5cabe76362c3e02f1043e38251c3ed85776be9a5abf3d3e58be3c"
            "5717c8be636f013e5d1e08be3ef181bbb145003feeeb8cbe5c5604bdea43943d07a5b6bd81065f3d5749ee3ae056533d6f34033ef8ed3ebe"
            "0c1c09bed80e2b3c34aa70bd036c24be3de9b43cee554b3e31318c3d821080be829140be39d0f23dc3ac2abec552943e6f3558bc97abd9bc"
            "e0733fbe0a36ac3e4babf8bd7af348bec0d786bd97f5b4babf6f3a3e60a538bdc16051bd3e16bb3ee590723cb54208be50cb9ebd7ff6c9bc"
            "73bbe93d5c77053e6d79b8bc788e093ecca5e23d0683503ef3d43b3d79be7d3d1186efbd2211cfbd33dbdd3d2d72693c1fac46bd5f0c963d"
            "989328bef72cc2bea57b1fbe0e080ebd461a333eb11d8a3e803a673dcb5bcd3c7b6aa6bd0df6123e6ee2833da7cab23d7fcb8f3e6808d0bc"
            "7df39abebbe9033dee10dfbd229f7b3cf9694abdfcf3ddbdb445743e96faa13dd2b36fbe118a87beff57193e6660cebe15ea07be30cdf53e"
            "dec423bef48bddbe10e7793c9a8aaf3c1022e13e015adc3e59a69a3eb098d13d628e91be245df83ba4710bbe726139be8356c33e84f89cbe"
            "11968ebd1a73b5be5be414bf0219d83da11c553e8e4a04bf4efeef3dafe9b3bd6ea19d3d2f610ebdbcc7c83e4adc903d47f3b5bef45103be"
            "24e67c3e9698a0be2b5cac3c4b67f83b958285be99d849bd60d28a3dc7a5b13e5c79823e600e5b3e32b9b43e90fb25be66592f3ef1e0abbd"
            "d7ebe43d7aba2abe8ad4f53deaddb2bd32f87b3c8d57afbe48add53df703833ea899cabd6de3ca3de7cc41bd459591be99bdfb3dfe34493e"
            "1ec02f3e9fa65ebe4adbe6bcb66f653daa5b33befaf4833dc0b958bda41e24be4fde0c3ee998c93d545f80bd5616ed3e5dfcf33d1ef4023d"
            "72d04d3c4407963d090ab1bd6b41223eb632a0bdcb081abd0f2f793c161f283ec151933e0ca785bd72edafbe8459da3d01fe953d901e39bd"
            "776c9cbdea5258bd8bd44fbe57f040bce4ca5dbed29952bb56979dbef21f93bee0cdb33e4dd63ebe6aa69fbd826729bfaadfa63d896d2bbe"
            "cbcc263d8029863f3d6309be5023603e26835e3f4117c93ed4647bbebdc9c43e64f089be3a0c6fbd17eb0c3e18283fbda02015be6bf336be"
            "e5ccccbeea0ac0bdac0b10be959888befa8ecdbd9b020d3ee84e3a3e773d0f3e487fdebed49231be62b42e3d6169ea3d58109abd4d0996bd"
            "fe015c3e344b0cbfe0a3233d45a52ebe710e8bbec22f1ebd6f4d44bff4b118bf47d4b6bc68dacdbdaaa017bfe7bc243efc6ce13db5ba313d"
            "ccc8063d39f9163e5ff0ae3d4730b23efe41fabd28420a3e2a0a17bece9d403d464b7b3cade8023e83e6823bce34823ce767a9bebbff573d"
            "3e4e053d5fa9243eed8434beb3e0af3d29ad53bee5889dbedaa7963d22df653d3177b1be492f383d988586be1fb9b5be01a6b2bedf2fffbb"
            "fb59e6bdb6050e3d7e6ecb3c60a7c83d3bbf2cbeeaef5e3e8e8717be4e60b43aa1ca58bd6a3258be7c5087bedd6688be85443dbe30b1ce3c"
            "b269913db599353bcda9cf3df7af91bd7c547ebc7e40153e5df621be66df983d2bbb1e3e3862a2be3b3627bd5dca1f3d0eb1c13d3b2f973d"
            "32c08bbe05f1debe453b6fbd0f1985be1d8f683e6128393ee49f15beec86633db29cdc3d8131fb3d3bc34a3ec5b895be52b2a03ed26ad43d"
            "65d508be924f323e7c34b4bcd2a485be9f06003e2f7d10bca4ea8d3e148381be25ab40beac3c4dbebc4c233ed48960be967bc0bc841c8d3d"
            "e7c325be09e77dbe06b54abdd1c4a63e7a675a3e7756b23e763b893e15b2783e03e3873a64db8abede3fd2bdfc10d6bdec4d103fdf5f96be"
            "2d598cbe6ae42bbfbcdb30befaa3173d448021bdae5ec5bd6dfe0cbebc1b2bbe295697bee228afbe7b4580be9832db3c582cd5bea21901bf"
            "658d6a3e3f63b0be4da0773e5e6d31bf031deebe5b0025bf7b6c4a3d04e28c3e9e326a3de4c4883ef778233e8640bebee02b893da418febe"
            "0189bfbe083dae3d151ada3ef3f50ebf02c2853b2ff403be293806be5d4a49bda43b1abe2ab70e3e5313753df2fb5dbedda9d53be56d63bd"
            "96c3a63d4cfccfbd0a1711bff87930be7c4f203e7f301ebfeee368bd492283badb1d15becc761dbf6a3aadbd7e634fbb6b972abebda3cdbd"
            "f846ed3a97f23d3d83b471be365622bec8b361be0213ebbef86b973ea2108dbec9a23abe7eedd03d114c1cbff88d2b3ed424653de7080abf"
            "d5df3ebe74851fbebac02dbf81aac2be5bf92d3ef32701bedab3f73d097fc93dcced49be1964d13e32dc073ffeb6c43ee1d7da3d9b89d63e"
            "9786afbd2b0a83be55d003bec7f60bbfcb86a1beda70bcbe77b2143f94d04f3fa1b9d9bd963b553d1d290e3f5ee5203e2e69e4bcdccbbebe"
            "4022663fb4ba03bf157b483ee2b8873e19ac193d82877fbe0aefca3c0ec8523dadb4a7be3201173dd547c2be42da07bebcb6acbe7ff47abe"
            "0778823d0b48dfbd7ec6833b4cc5613ef1ba71beaccb69bec7ce433e13574d3e22fdfd3d431582bc3816f0bee449a0be4f560cbe9bd6cabd"
            "61eab1bb8febe2bd413d6ebe231a20bc753e31bfc9f7b0bce70e55bc801ac0be38b99abed830493d7b88b1be23ba93be1d51a73d52e1403e"
            "4b149ebe66dfd0bd5cf29fbef25524be1f50803edab58ebc7ca868bd09d77dbe9b714ebb461a9fbe9a22243e6645253ee80a55be9d36873d"
            "541b063e028af63dfdb544bd787043bea63c723dd091debd9273abbeb67245be6f880c3e8586713e7bc8babe604a0b3d76177c3d593296bd"
            "0d7092be8335b8be8703983eba77ac3d869197bec83ec7be61b95e3edf999dbe972c5ebebc7ea03c72f0a5be636197bea5bc5a3eadcd343f"
            "9350573e295e5a3ecb3bba3e62f41dbe2d29d53df40abc3d4e860cbeda2e6bbe2f0eec3cd3b9aabeb03b51bdccd9febeeb8f9dbec8e654be"
            "fad6843d25383fbee621443e11618dbe7706273ea9a8a63dcdfbaabda7f910bd040a083eac65a13dafc5ac3c2842babd8226bd3d4ae39fbe"
            "df4718bdbcf9ddbedfabaebe60629c3c39d63cbe5a1b6ebeb27c6cbe709a21bd8d1d11beab8ba0be6ba1f53d2d45763d5c7a723ec4898b3d"
            "bd8c0d3e0bc3173f0326823c7760873e0ec562be74e0613e70d50fbdf959863e1743d43db2fe113ed15e16bd883f25be43b0fe3d7273453e"
            "058b13bea704143c58adbfbedc749ebe6e38303e0025733d53316bbd6f03b4be81c103be08bb37be53f1f4bda6d25a3dbac534bda26e09be"
            "98b1333e03d935bd631376be33f50e3ef90043befc426b3ebefca4bcac32d43d613d4dbdf51202be0caa27bdca9a0d3e88c1d9be794fcdbe"
            "0186bd3d20155cbb125673bb2c81ddbd3635bcbe6a653bbd7a5ff03d63e2903ea63e92be0af741be498e94bc74c070bf2b952fbe8ec0c2be"
            "92c4acbd1dbc15bfe90e653ea6078abed9311f3dadc83d3e2dd9fb3dc12420beab657d3d6639373eea7f133ea94d28bef820f2bdde24543e"
            "8ab3983cf6e342bdb0f2c83ddc31eb3dc645703d0ce5f4bd84b3063d9b2ba13d5c1ddebcb4469dbb899c12bd48155ebe3c9dc53daf43ec3c"
            "ec5810befa52e0bd3af1a2bd5824cb3dce820fbe9b3e0a3e2f0649bda9133ebe06dd1d3ec9b2ad3b80b2c0bc9a5f1d3ef670fb3d6a72483e"
            "c8c78f3dc39be23dbba9e7bec2d61b3ecaa5a1be0d49f13d996485be8c059bbee118153f81cf85bd273e86be432f9fbe8a6a03be3e95a5be"
            "5509873e2c03d13bfb138dbe9de315bf68fd583ed92189bd1651fc3d07e8a2bcd1eda23e5b1e07be7962ff3ef1f2053f375686bdefb36cbe"
            "b873e33d59ee9fbe2fceb63e4a33acbedc01ecbc50b369be30965dbe4d817e3e35c1293de14cbdbe"
        ),
        "<f4",
    ).reshape((48, 32)),
    np.frombuffer(
        bytes.fromhex(
            "b949963ea4e3713eb1bfa5bd4040afbd81e2773cc705913e2d2f47bed9bf873e180c253dd946013efd0d093e27902a3eaf3b2bbefc1d16bd"
            "f0059abd9a638f3d205d103ca637763edb2010be88ebc1bd6b543d3e430e7a3e1f5c863ea9eb683e6fee4ebd50f3a63e11bf083dc15c613e"
            "aaf4ddbdf751ebbc5f9cd93df5c8a83e"
        ),
        "<f4",
    ).reshape((32,)),
    np.frombuffer(
        bytes.fromhex(
            "ce7479bdbf1521be94b419be463ec8bea16341be20c60ebf7b97b13c9f1e3a3d1573d83c0f297e3dd33453bda42d44bdd61961be52286ebe"
            "13e522be984580be0d12ecbdea80bfbe6ded51bc552316bd108c16bd8d9763bde02cd43daf64873db6f02d3fe653053fe001913e6d37223e"
            "978d593ebdbff93dcfb3b03d2274943dc1c5a03c35c8683d492b7e3c1c7f963d38b614be9e46663d62a3ab3dd0d756bd933bf43e4588f43e"
            "fa9acdbc4d5037bda0a3e9bab941a6bdda4469bd63c3a9bd0a2102bef2e3923c9502f5be3115d6bd5eb5ccbec4291dbed1ee15bd840423bd"
            "cf08ca3dfd2e3b3c506d693d206a1e3daad48abe542cdcbdda16a2be1a470abe8a9523beaa588fbebc37afbabee3903b51d195bd7eb027bd"
            "3ea23fbdbcd3c33c8b1dbb3e8482823ec204103e7dbdf6bccd3dbd3ee88b993e4880573e559d013c60027d3b77e3333e9f57de3d5e88043e"
            "f8b5afbeffe28abc22cab0be097c85bd4dc4bfbee39e86bc2ad0703ddcb85d3d9f968cbd677f913c5decb23b25c5f1bc104e103dfe81163f"
            "41fc99be9448c6bd84aa28bebc4bbabe8341eebd2fe653bdb1b444bc1530a6bdd531d4bc359d7fbdfa4c013ff5113f3e1efaff3e5bf3893e"
            "3d41e93e706ce03efe184e3e744e283ef6f3fc3d463d423e2a5a0e3e1889453e2282cebd44a93abed5b541be13d00bbe60e754be9f92e6bd"
            "23c8edbb74dca33cc89b283d0ccfa03ddbbc40bd888a53bd266e07bf0c8e8abe5198adbee37640bdaf58b6bd907c0c3e14b85cbcd45656bc"
            "b857efb9c66031bb6f2099bc1fe34d3c292f883ed4ab333d4c168f3eca73e23e0089ba3e55cdc13edbc8113ea9c2fbbd6fb48bbe7a28e63d"
            "c3a118be6117553d1a7c433fcbf995becef2313f3f76e2be2d47fb3e635abbbe4881e13d5412973d7286233d3cd19c3df1a40c3d2822933d"
            "6495023f413bf93decab363fabc2553e701dbe3ede7e37bd442ecfbbdc8cea3aa470233e8de92cbc7ed61e3ef775ebbb7255c23eaa8011be"
            "ddf7213e911605be483c413e130d65be1e839e3e70c2953e4553b53dc12d9f3e0901b83d2f6b9c3e3c95ac3e95fb533d347ea83e1e4f8e3e"
            "333cd0bc3962cd3e27fab83d6f02393e9f49473e1774173e8c691d3ef1dd283e0430533ef1003fbecf775c3e52b61dbff4ebfbbdcd0534bf"
            "24d3503c5aeeb5b9dbb85dbb14eac33ccf0efcba5c27563d9df5ab3e8c3de63e8117733eb69e163e010aa53d578323becf0026befb44febd"
            "4dbb41bea0ae11be25a038bee80605be8b252f3eafc9503f02fcd7bd1a753c3f08858b3c7f5d0f3fbede10bdbc1e6cbbc8a18c3b746107bd"
            "90dbd1bce6b10fbdf68cb5bd43fd123eb3650ebfa2cac8bef4b922be5bfe50be228420bc783a0bbd9afb2cbd21094dbcb14e73bb0c1e23bd"
            "c3e27abe6e5089bd69b58abebc7ee1bd5188e6be7f920dbeda2fafbd25aca7bd1d286dbdd75e8bbdf2d4aebd94c4a7bd032a7e3ec7664d3e"
            "0f52f3becb7fefbedbab02bf690e19bf59c9f13d774d993d5d91f93c6c1d933d0a31d73c040e803db55c77be560a54be79a1a8be11b49cbe"
            "a5c499beacf463bda94afebc2c3bf6bc499e413da75525bd6b9b883cf5d1d9bc9badfe3e4a5fca3ef0d79d3e6814ad3cd890283e0b60f9bd"
            "9472b7ba5c118abdf150723c2c6764bd6f69e13c56f696bd497b4ebe43b77d3deeff03bf7b9a18be5afc49bfe1ecffbedc99de3b240f73bc"
            "bb2c84bcdb7cce3c85b75dbc1a55503c865f2fbe0c50073fa4f8ddbd4d5e463fd900eebeb2930e3f14cf88bd8d5a33bdac3793bc2ce95bbd"
            "1ebdf6bcadcc55bd96720c3f14519a3e2475093e0b69693d5364d2beb98304be1ae56d3ca785893c68b8a4bc538c953c1e489cbcd66ab93c"
            "9f0a5c3e4e8086bdfcacd13ec83a353ea773463fc56c2e3f089513bea28880be45f1f9bd608f75bd4222853d5ebfb9bdf1eac13d9da44a3e"
            "e5371bbe692eaabdf9aa42bd8e4b53be63dd91be65fd8bbee5e408bd250385be773487bc342982be9692023df823303d426824bc92a1b5bd"
            "dc06a43c59f788bb25c61cbd5c08e53d21272a3dc115f3bdd38f33be729fe1bd34c6c33b3a584abe84cd89bebd2459befde0cfbe936dcfbe"
            "715a99bbab928a3d60359a3cbe9f8ebd60bcb43a7d1f00bd"
        ),
        "<f4",
    ).reshape((32, 12)),
    np.frombuffer(
        bytes.fromhex(
            "9a3180bec40575be449b49bee80db8bcb33a4abe892a0abe69aae03d0311043d4003803d80490bbd8ad7cabd988890bd"
        ),
        "<f4",
    ).reshape((12,)),
]


def patch_step(x, state):
    # 18 срезов достаточно, чтобы восстановить все четыре окна.
    current = token(x)
    ring = state.get("ring", "")
    previous = np.frombuffer(bytes.fromhex(ring), "<f4").reshape(-1, *current.shape)
    rows = np.concatenate((previous, current[None]), axis=0)
    state["ring"] = rows[-17:].tobytes().hex()
    sums = np.cumsum(rows[::-1], axis=0, dtype=np.float64)
    widths = np.asarray(LENGTHS)
    total = sums[np.minimum(widths, len(rows)) - 1].transpose(1, 0, 2)
    windows = pool_block(total, widths)
    standard = run_patch(windows, PATCH_MEAN, PATCH_STD, PATCH_WEIGHTS, False)
    mirror = run_patch(windows, TWIN_MEAN, TWIN_STD, TWIN_WEIGHTS, True)
    return (1 - TWIN) * standard + TWIN * mirror


def run_patch(windows, mu, sd, weights, twin):
    a, b, c, d, e, f, g, h = weights
    v = np.clip((windows - mu) / sd, -5, 5)
    if twin:
        reverse = v.copy()
        reverse[..., :8] *= -1
        v = np.concatenate((v, reverse), axis=0)
    v = v @ a + b
    v = (v * sigmoid(v)).reshape(len(v), -1) @ c + d
    v = (v * sigmoid(v)) @ e + f
    v = (v * sigmoid(v)) @ g + h
    if twin:
        v, u = np.split(v, 2, axis=0)
        v[:, :2] = 0.5 * (v[:, :2] + u[:, [1, 0]])
        v[:, 6] = 0.5 * (v[:, 6] - u[:, 6])
    prob = np.exp(np.clip(v[:, :2], -40, 40))
    return np.concatenate((v[:, 6:] * 65, prob / (1 + prob.sum(-1, keepdims=True))), -1)


def apply_models(obs, state, x, tc):
    values = np.concatenate((x, market_slice(obs, state)), axis=1)
    utility = utility_step(values, state)
    scales = patch_step(values, state)
    avg = (1 - PATCH) * utility + PATCH * scales
    return np.concatenate((tc, avg), axis=1).tolist()


WEIGHT = 0.45
SAFETY = 8.0
MIN_L = 3.0
CONFIRM = 12.0


LENSES = (3, 7, 12, 19, 26)
DEPTH_DIM = 34


def depth_row(groups, scales):
    # Объём и расстояние между котировками измеряются в масштабе своей группы.
    blocks = [[0.0] * DEPTH_DIM for _ in scales]
    for i, kind, side, n, p in groups:
        base, low, high, clip, cut, unit, tick = scales[i]
        v = blocks[i]
        if kind == 1 or (not kind and n <= clip):
            v[0] += side
            v[1] += side * (kind == 1)
            v[2] += side * min(n, clip) / clip
            v[3] += side * (n > clip)
            v[6] += 1
            v[7] += kind == 1
            v[8] += n > clip
            v[9] += n > clip + 3
            continue
        sz = n / base
        large = n > high
        small = n < low
        v[10] += 1
        v[11] += sz - 1.0
        v[12] += (sz - 1.0) ** 2
        v[13] += large
        v[14] += small
        v[15] += sz > 1.8
        v[16] += sz < 0.7
        v[17] += 1.05 < sz <= 1.28
        if not kind:
            v[4] += side
            v[5] += side * large
            v[18] += 1
            continue
        d = (p // tick) / unit
        v[19] += 1
        v[20] += d < 1.5
        v[21] += d < 1.5 and large
        v[22] += d < 1.5 and small
        v[23] += d < 1.5 and not small and not large
        v[24] += d < 1
        v[25] += d < 1.25
        v[26] += 1.5 <= d < 2
        v[27] += 2 <= d < 3
        v[28] += 3 <= d < 3.5
        v[29] += 3.5 <= d < 5
        v[30] += d >= 5
        v[31] += large and 2 <= d < 3
        v[32] += large and 3 <= d < 3.5
        v[33] += large and d >= 3.5
    return np.asarray(blocks, dtype="<f2")


def depth_features(u, liq):
    z = np.moveaxis(u, -1, 0)
    n = z[6]
    vote = z[0] / np.sqrt(1 + n)
    direction = z[0] / (n + 1)
    tight = np.minimum(1, z[21])
    active = np.minimum(1, z[13])
    rate = z[20] / (1 + z[19])
    abnormal = z[13] / (1 + z[10])
    wide = z[27] / (1 + z[19])
    low = z[14] / (1 + z[10])
    a = z[11] / (1 + z[10])
    return np.concatenate(
        [
            np.stack(
                [
                    vote,
                    direction,
                    z[5] / np.sqrt(1 + z[18]),
                    vote * tight,
                    vote * active,
                    vote * rate,
                    vote * wide,
                    vote * abnormal,
                    vote * low,
                    vote * np.minimum(1, z[14]),
                    vote * np.minimum(1, z[31]),
                    vote * np.minimum(1, z[25]),
                    vote * a,
                ],
                -1,
            ),
            u[..., :6],
            np.stack(
                [
                    abs(vote),
                    abs(direction),
                    a,
                    rate,
                    wide,
                    low,
                    abnormal,
                    tight,
                    active,
                    liq + np.zeros_like(n),
                ],
                -1,
            ),
            u[..., 6:],
        ],
        axis=-1,
    ).astype("<f4")


QUOTE_MU = np.frombuffer(
    bytes.fromhex(
        "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
        "000000000000000000000000000000000000000058a9413f7d69c03e254c303daa1a8f3e8f7ab03d6a5d5d3c6770843df3560e3d75e5db3d"
        "bf770fbeb5f93340998e1e40436f523d02ce9a3c0b241140f8544a3e60da853e075c993e6604873d7136013ed283563dd749393f82b73a3f"
        "55ecc43f0d5f513f96d75a3da92cfe3a7e32433faddd403ece3d353f0a94563e12d6993ef8e7e93d779a8f3d7d28d73c3f728d3d896d9a3c"
        "4bb4a03c00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
        "000000000000000000000000000000000000000000000000134f903fbd0dd83ec83e5c3dcba4db3e4036f63da3c48b3c1aafa53d2ae25e3d"
        "004a0f3ebf770fbe6877d340b768ba406904f93da810323dd9a8a9407e6cea3e6b701c3f0de0323fdaa7233e13ba963e3f13023e1037d83f"
        "7cbad93f7474664058c2f43f0767ff3d8f94943b5337e43f859ee13e9ef1d33f9d6df93e2605353fe401893ef67e293e9f077b3df8f5243e"
        "9426343dd26b3b3d000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
        "000000000000000000000000000000000000000000000000000000009957b73fd8f3dc3e0f66733d421f013f2db70b3eb191993ce002b73d"
        "f532923d9b32313ebf770fbe0b2a3541b5b91f419cd4543e163d933d8b741141c690483f0b1c863fe945993f284b8d3e0829013f1494603e"
        "f6503940430d3b407462c540d54a514035ed5a3e57ccfe3b9c1c43409e70413f8d413540e768553f98ab9b3fd3a2eb3ecf85923e339fd03d"
        "b5518d3e3b609a3d92a6a03d0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
        "00000000000000000000000000000000000000000000000000000000000000001600ca3f719cc93e5b8a7b3dc2bd063ff2051d3e3b25a43c"
        "7725be3d00a9b33d7c684d3ebf770fbeef738d410c3d7941d110a13e4da6d33d65e86341fd68983fd1facd3f88bfe93f2cadda3e0e26453f"
        "b9bdad3e02d0914091c694401c851941ccc79d406ef1a73e60ac443c5fe692401d57913f7e97884014e8ae3f15f4f93f84b53d3fb3a2e63e"
        "ab501d3e5d86d73ee634ea3d6c30f33d00000000000000000000000000000000000000000000000000000000000000000000000000000000"
        "000000000000000000000000000000000000000000000000000000000000000000000000df0dd33fc74fb93e2732783d288a093febc4253e"
        "bd9caa3c3e4ebd3dc259d03dce0a683ebf770fbe0c2fbf41ab54a84154fed73e64570a3e99b09a414ea8c23f48400640244b164035d8103f"
        "5fb17d3f1121e63e5d9ac7405b80cb4004a14f411911d3401f2bda3e6a60853c07e9c4403383c13f9ca9b640f444f33fd20b2a405d16823f"
        "256b1a3fa0d9503ec4520a3f5ce3143e95db193e"
    ),
    "<f4",
).reshape((5, 57))
QUOTE_SD = np.frombuffer(
    bytes.fromhex(
        "a4307d3f7605f03e35434b3e404f843eb938f13e4ef7ad3e883f893e389ea13e0ad7233e1d098f3e979fab3e4730233f0a1f8c3e14851740"
        "20690c408e169c3f0647763e3e2f643f8e95ad3ea718233f107c8f3e8ea03a3e6eb98a3e62f7363e0ad7233ece764a3e348b3b3ee2819e3e"
        "2e02373f1d861940ad030d40a91d723e0ad7233e0b58c63f7e14653f2beb4d3fb550813f33aee73e1d5e0e3fdc76cd3eab2e5f3f22965e3f"
        "d051a43f1a2e663f8522a13e0ad7233e099e613f855feb3efc095b3f1484003ff8c82a3f556ec03e37b5a33e5615423eb908b63e1180243e"
        "3d22353e50ffb23fa962fe3e2e0c853e0c8be33e4bd03a3f486e143f35badd3e8346023f05fb733e90c7f33e6426193fd5638b3f1443e03e"
        "a229984037768c405f4f1740b3c6cb3ed925b43fd99e0a3f3acd533f3a49863ef1cb4e3e61b4883e0aa23d3e0ad7233e9c0d643e5347683e"
        "dd9eb13e2e02373fe30ea4409a779440449ec53e6e4c513e55b43940c2adf03f7ec2d63f9a0e0940be9b7a3fe010913f48d45d3f0ec7ba3f"
        "a908b83f86c21240d34bbc3fda141c3f0ad7233e9771ba3fb238453fca2fb53f27f45b3f0319a03f5498293f2dd7163ff3fca63e70d12f3f"
        "c92a933e2528a83ed221dd3fdef4fe3ebbd0973e1a73173fd719713fd1c3453fc7510b3f11ca203f8b57983eb0b0243f4444503f6285bd3f"
        "b70f0a3f7a17ed401044da403a4e6840e7f20b3f233df13f00aa3a3ff843773f5f6c7e3e62864f3ecfab843e8f52353e0ad7233e1ab2663e"
        "f8d2833eaeaec13e2e02373f0ec20541e238f040302f063f30b5843ea4dc8f40bc0b3e40550d2940e4a6584019e3c83f3d71e23f5aa1b13f"
        "7f5d0540b08d01407cf15c40cf3402403d6c6e3f0ad7233ecad2014037b28c3f0af7fc3f78919e3f26cbf23fd4c77b3f7244643f7fb0e93e"
        "221d863fe9dbd73eb3b6fb3ed4d2f53f40d2eb3e4116a33ed86f393f63c6903f2c93683f3af7183fa8182f3f55f9a23eb8f3453f6fc6803f"
        "0ba9e33f26aa153fb489204131871341635a9c40d179313f3b501b40950d6b3fed168c3ffea8743e97f9463e60e37f3e3854293e0ad7233e"
        "82be5d3e7ed7903e1807cd3e2e02373fa9e6484153473341c7c3293f35349d3e59a7d540c7588640bcc46e40583799405dc20d40181b1f40"
        "c14efa3f26083840b114304065a6a140e7922c407c14a63f0ad7233e48e42a406b04be3f6a8a28402dc5db3ffe3129402be9b33f7f2ba13f"
        "d5bf1a3f795bba3fa929123f0d632c3f8610014088b2db3e8187a63e43614e3ff9d29e3fa3c87d3f90df193f3fc12a3f8b6b9b3e09bf583f"
        "67a48e3f1361fa3f0051113f72b63e41bd2a2f415663b94044cd503fb70938402507863fba9d943f86056c3e7a063a3eb326773e0ad7233e"
        "0ad7233ef00b4f3ec7c69a3e3457d63e2e02373f6e0a844181d76a4142a4483f3d63b23ead9e0b412c20a2401001904009deb840bb362b40"
        "8a693f4094e1164074a86640a5ea5940a895d140662850403c59c83f0f2a473e04b44c40c833eb3f7efa4c40521b0940c8ee4e40fa27e53f"
        "159ec93fe0523b3f856ddf3fc6742c3f103e4c3f"
    ),
    "<f4",
).reshape((5, 57))
QUOTE_WEIGHTS = [
    np.frombuffer(
        bytes.fromhex(
            "d23ee23d714ed93d533c573d0e3ae03c12d1bf3d0d97383dd479fbbd4acb4dbdc51d01be62846abc609792bdcf35afbd2b10ad3dbaef3bbe"
            "ae60cfbbb638903ddc35193e7e6670be55859c3bc837a43d054b283dc5d266bd8ea867bb0e0644bd4766b1bcef5fff3ba6d5243d471b3abe"
            "1923723eb3441c3def3cacbdfbb5cd3d086bb53d4108903e523609beed16b73d3f41a3bdb5cc813c2c012c3ef0319cbe4f6626be702864be"
            "029a6e3e3648843e8df0803e78e869be9074423ddb720cbe64db4c3ef56bf43d7ceb853d59ede83da9921fbef7ab09be2508ae3ed8e1b0bc"
            "16ab5b3d3aa470bd5216853d1e800b3e35a317bee4cd78bd53006cbd76a0953dddf0593d16df193d9946463d635ebbbd1ff71cbcf229d8bd"
            "f25429bee92c653d1e9bc3bd757c94bd7547f3bdb4aa48bd17ae0d3c81cf94be9b6401bd6b6a8e3d17f8593d6789bf3b945e9e3d9a21cd3d"
            "07fb533c29fee73d17f9bd3c5366a6be024ddb3d983a2fbe936827be7ff8153e175797bcabe2bebd2f3f10bef1a663bd6bc4533de2033a3e"
            "f7d2febdf7df433e480d5cbf6a2223be1c30be3e1ea8a33e868732be388c05bf6406a0bdd5ada2bd7e24183e838cd03ee96b513c7010103d"
            "9e75013e3f0b83bd220184bc95e83cbdd1b3e23daf86703e514d83be4125923dc6e60ebe65965f3b86c0e3bca2362cbe614b3cbe30547cbe"
            "41052bbdf2b0eb3d66991f3e5dab843e943f4abe3b6e3abdce344e3e950b293d1a77da3db62d3f3e32aba5bd337ffebdfafa85bb44e4e6bc"
            "330e92bc220284be77c55b3dd8b6cdbdbce0303ed8dcb2bdca5c7e3ce46727be89580c3d2b2009be17786abd7929a0bd6515993ef539a03e"
            "6c1867bd92d54ebe5f3362bee4b3aa3ea36ab7bd997bbabd083241bdf682c53d6ef7dabdd4c831bc415039be23ede63d11ed7ebdd8bad5bd"
            "470feabc9ce1dcbd80d90e3dbad77f3ca5ea953b28d6a23e4ab1e8bd480c283e7a87083d150d003e0014133e49c472bd354531be3fa7bfbd"
            "4381d93d8c5dfcbd7a0c113e0ec5f1bd66b0d33db1c4ac3caa86623b774fa13d12eb71bbeb04a23cbf9b17be090301bec62eea3a6a0710be"
            "12cf2cbda7750f3d396363bedaf4193dcadeeb3d02575fbc00521dbe23e23abd5f8e853dd16305bea9f65f3d978d933ea33d20bdf06d03bd"
            "133283be3e4a583e1294123ee6f4c63d892448bec1865fbe5b88023e9cdc663e68d742be4125003eebf3103e816dbc3db149cd3dcf6b683a"
            "2ba6fa3dca27353d59279cbe721de23ddc7067bedeff8abcfbb294bea2d8423ccf763b3d144ba7bd3659c83de210943d69a2f9bc0e9538be"
            "cfcaa7bdec5d9c3e672c0b3e013d223ed0f9a3bdaecebbbe6b56673d3bbf863dd4ce2abed5f2143ef03c973e10ae733c2a9ec8ba1372bcbd"
            "0134abbd462b83bd0034fdbc2d8a8e3ebe8298be3a3310bb6c4211bc91999ebdc29c483e0def37be9fe51c3e8d6b913d4459943cbf0873bc"
            "e42a463d2e9571bd7423563d8d6690be37d63e3da160a73cd61d2e3e4b1cf2ba8e87aabdd37b5c3de7a73b3dc6038ebe14a94b3d4008493e"
            "f3010f3efa5f7b3ddd0f183cb2b7a63d351d143e8ccdd9bd9b6ac6bdf524d03d956302bed5d7353d9d212c3d85de37bc9db5dc3dc1bd08be"
            "fec6da3cbf28b03da45b223e54d3883d0e0e15bc83ff323dc9ec0dbe70ebffbc1948b9bdff2ede3d15cebebc4f62ccbd54ce213ded3466bd"
            "875c5abd6106c33df2a601bea691e23c38dd843e257195be389b4b3dfa3db9bc0595d83cdaab59beb3beb33dc3d98f3e39fc383e4c6f5a3e"
            "b6cb953e4f0c08be053b3fbe2bbaa83e3f4da3bd9c62be3e557ab1bedc40533e672097be5bd2923efcc0ba3e4be439be29cfa8be105221be"
            "1bf5acbed5f7cdbd82943cbe4c8ad9bdd656893e2aacd93c0ff4df3eefa8b5be1dd3e73e722cc5bcec05213e81c7c13d8c029dbc653253bd"
            "cfd460be22f4e13ac81f443e3f86cd3d880682bdf5f263bd0059123d7ede1d3c939e06be1584853e6bc246bca0f665bdf0729ebd32da343e"
            "9758513b103fc3bd8c98c3bd0ceb803ddc54073eb1f5033dc1bf473d1a07013eff45f4bd8487523d62ebb2bd27d637bcd25b693def87793d"
            "efd1a1bc7c7ff5bd72dc773eab6e1abefa64253d56b6003dd20ebdbd0a00f7bdca953cbed45dadbcfa3603be52c2c5ba1478473bfdf211be"
            "9ab8edbdff90d63e1b9c5fbeadd5803e5509dfbe236d6ebe868c9bbc50224c3d64f4803c8607483e8567cbbeae96233c2c30843e20c66d3e"
            "1ac50a3d61eff9bcdd5201bf7260f7bd9c93273ecaa183bd3287cebd72e6743d8da54c3fc7f69e3d7c21e43d30d4843e2059ad3d8ac1c3bd"
            "16b0243ee729133e9fb75e3dc2fa1dbeeab6b73e4081df3dc0dc673d3daa823d5bf5edbde41b333e53676abeabd8c3bdcf9251bd7cfa22be"
            "e85b4d3d6601e13cac3fa03e838b51be09248dbe6cf8153eff26e73c57ccd53dc7b01cbe967a18be16403b3b7a8287bd5039da3c80dce1bd"
            "4aafba3db8308e3e826fbfbe5ee102bcb6f899be5e4800be77df9e3e0a6b19be291584bcf638c33ef3bd03be5b9263befc66afbd7d8a27bd"
            "6d81283d5b368abee42bccbe3fc309be787e7b3e77aa6c3d354e3a3ed73748be9b17a13ea814933e4f68ff3d6c8d17be5240443eee1706bf"
            "3bb4b43ed29514be8b84033ebad5bcbdf8118c3d0ae1a03d8f8faf3ef82b1cbdbd1057be7f5400bd7a30ca3d71ec4a3e797982be9e3c813d"
            "5c9de73e943513be1e7fbe3d8223313e03ab82be99e79d3a614401bec83479bec90d6d3c4f6c12bedb4b72bbda4601befce8adbef4118ebe"
            "96357cbd3a8f1c3d12fc92bdffbf643d73d803bd804432bb2e144ebda26d34bd8fd2acbc5d75ddbd4cd1cebd4b19e0bd43d88a3d7e030d3e"
            "aabf363d1d190abec7e6a53c37cd2dbdd505693eab9227bc7c09523da712b9bd21be4ebdfff6113e0008983da6d9debcc309433d12e0a7bd"
            "64b269bd652b43befc2c03becf7f19bd4b7794bdeeb1ae3dca8ecf3cdf1a313bbc0c0e3d4b02cd3c466347be90d7b7bd7bbb033ed26c52bd"
            "f3f0943dc80ca33a2f041ebe3e8313bc79f61c3e50c1433e66c9823e314167bcb55bbebca824b8bcf0957abe3b5c163de1db73be5d0aadbd"
            "3ef6c5bd72efbb3d637e5cbd3119703b18ad01be8295e8bc55b3e7bdae3ac1bbf382783cd1f9013bdb71aabd84e603bec094dc3d58e098bd"
            "07f25bbc5078433bfa943cbe9bdb81bdc7fdee3d5a87d63ccab104bb4a0c023d2b6f04bd9323fb3da453743d482c9ebc8533853d81fe18be"
            "3477e2bee4b5a83b7787a83da77c403e97a8b83da566053d8872a6bef45999bc653beabe11d8f03a3fd467be8f72efbd92d355bdd3c67b3e"
            "14b53fbe020b273dfe22be3da7f4bb3e3ef9033ec02425be1434533d924aaabe935ebabccb8a2f3e77d44a3c37b730be97aa073e4feb90bd"
            "383b89bcbbf17d3dd5fd603dbe0400bea6d6ea3d5b5a0bbd366a2cbc524692bbb7ba5dbeacbf93bc6335923da5637dbdab98283e199a223d"
            "411d2b3e43a880bc4ae9b03c32fd81bd854944bdc2a0a6bd223777bede3ae63d4e6c3d3e838f0f3ef1a5823d837a3d3e80695ebe49fe8f3d"
            "2e5e1d3ebebc043da51bbd3d359509bed4ec1ebef6ea2abc9225133da3b1013e7dd2f53b841e09be4cb798bda0411a3efaec813d6ec6c5bc"
            "46d064bbba15ebbdad6ca43da796853dab956dbe7707a73d3914ec3d797b9ebc7783ce3d307322bdfe7d8d3deaf5a03c6d683ebebe09d1bd"
            "546f733d207cadbe9f8647be720051bd5fbe81bdd4f098bd55bd9d3d81ee15bfe1374fbd0a04e23ece15c93ef897983d3fe91fbeb7de293d"
            "ebf79d3ea47a09bed52f833cc59219bdcd3890bed167c9bdc25d07be4244c53eb069d1bd1accb7be009407bf22cbef3e56ab93bcc88c50bd"
            "b0a926bd0930833c6958c7bde064213ecfe2e8bdbd9b963d459244be5daad1bda01014bc5f20c43e8920923e7481b9bd04c4a8bb193ee23d"
            "12d5ae3c62c0f7bcc0f2293ee9198e3e32d8853e8446a33de1248d3d014104ba8224083d8a252bbe8e321f3e3af33fbdba81463ece35a1be"
            "bb37f0bcfc71063e30637abe50916bbc6e42ac3d2fd60d3c3302423e769565be01b872be848a8dbd79d6d2bc9eea62bbddf8173ede6b75be"
            "a71fc2bd8ffb443dd66b96bef106a53d7794e93d8245e53db72c5d3ca7a87dbcb87d1a3e796a60bebd05c6bdda2484bd647d9fbca131ed3c"
            "c7e8e8bdabab01be56203ebe9cb73e3c53d77cbe09b2e73d638245be0aa2cebe44a9123d5e03e03d1bf5a2bd160f16be80ff263e8fe4923d"
            "456e16bd4d0f8abe8bb4d43c4146afbd2466f7bd4b5375becbebeebdaec29fbee62a203e00b674be1d5cce3edb21963e005fbdbdf0dde13d"
            "fff40a3ded841abdb184e3bed57bb23ecdb29b3ef5a468bfa20b853ec6aa273e2d8941be8ff015bfbcaecdbe0f27adbc69672bbe483bd6be"
            "7994803eb51a453ef5795b3e351866be7704a53ef43f03bf4e3861bebfd78cbed04a073e3cb629bdd88cbfbe2bb453bdbd93993ee8159c3d"
            "88496a3d6642acbd8574943d0907693e178c07bea78bcd3e0b2007be80da83bcb807053c8912843e5e39993d9600b43e74c2453d8bbc973d"
            "eb255c3dbe8ae4bd0b8acbbb71ccf13c1e2bf13d57f1983ed679d0bbd7acb9bd941308bef57c05bec9f7ef3d7a52af3d57294ebe27084fbc"
            "6b1faf3d93cb5f3e594cf13cb4865abc473f443e372b0cbcdb4002be655d0c3e80eef9bc1020a03d9e3f1f3eb61a4f3e48ceeb3a4f03df3b"
            "08dfd03d466d143e88493ebe09d7df3cc88ccdbd2069b3bd669d3d3dc1a6393db784993b726b32bdd9bcefbdd60ad4bcae1763be6983123d"
            "a1e713bd9629afbe546caa3cf7610ebd4ec70d3e11d789bde214313e0b309abcfb8a30be01ca8dbe009e1d3ebd0ac73d52a29abd4caa1a3e"
            "ebc1a53dc43d263d65601b3ec17a003eead3ebbb271ca6bd168b95bd3e5afabdd5d58bbd0413d23d775479bddbe9383c526606bed613b2bd"
            "6036933e4efa1ebe147ad5be42d12cbf9a28c1be226ffbbde23708bf6bd3cabee352a8bec10ceebe3f26fcbe2ee0fe3d0199c7be15c0873e"
            "fbdff63eb6fc58beccf0f2be44c5c2be9908aabd307925bd7ad90cbd30d098be937ade3e7bad08bfaeac56bdef7339bf92eff33d8cd5b53e"
            "d7b5dc3d2d8616be871ea3bd03f37cbd4f31b63dbba6f93de0403cbddc63923d95f259bc3c6b8b3c2f75f23da6b1c6bbeea7f53db4288bbe"
            "c79b85bdad5dcbbdaf3e3b3c527821be364e46bc5004523e1abd60bd196753bee257583e82f211be853af03dfa5d30bdc8d52bbeded43f3e"
            "3a4805be3c46833cd60a103c33c8813edb3040befe0dcebdb03d1bbeb5380e3eafaef8bd09b7abbc739e2ebe2cfc7c3d2048d9bd9df1a43d"
            "b0b826bed15a9d3c8ebb663ddc943d3eeb7253bd766a1ebecb4be03d483f9dbeda4a87bdf89a70bdde7a8bbd2c0080bd3af0933c4ffd2f3c"
            "fd7d2dbff50fe9bd500786be54e75d3d1e075abd4d3039be7c8a9cbe482bccbe166f60bf95e82b3c6c2903bd3adb07be386525be50e7b93d"
            "df422b3eed3e1dbe23a6cdbdef55203ec12b5bbe0081ce393c77e93bfc41973e34ce8fbd398900be9dd339be93b2d53e78f104bdc88e753d"
            "d5988a3cd3906e3bcb3f63be4e5ba23da669f4ba7f010c3e817534bbd1262abe8665ba3e28b3193ed47a613d7fd5233ca775ebbd69823cbd"
            "abebb23debaaa0bd11758c3dca4c923dbfb92a3e4e3187bd1e6911bbc4e025be79321abe57f74cbde712f03dcbeba4bda6e506bd974cfcbd"
            "06704bbc460ebfbecc69c3bd85bc7c3ec533a3bd160a823d47219cbe8756e5be78f596be3239f3bb2889e23c51efeabc2a441dbe0c60e83d"
            "0a5a99bcbe0a8bbedb73a43e28cd063e337b81bd9a79873dcc321b3ef55d70be759b20bea1ed52be4fb664be1d9cd53c69314e3e5e4c2bbe"
            "5b5516bf91fb36bee715f8bdc021e9bd67149d3d89be6cbe95a91dbf7006dcbe6da666bf26bd1b3e2610053ef54125be3c03f33d7f7feabd"
            "a0be1e3e28b9703df28f2bbe850b1ebdc3b0ffbd91a14c3e7f349dbd706e78be55dc873be7b6bcbd1a5f923df1b91abca720c23d3639b83d"
            "cd44c8bd6b3762be4efa03bc4412893ddc813f3e5b1b41bdea5a42be6e5979be44f9b53db365b1bdd54ceabcb354b2bc70cd893e8499063e"
            "07a7163ef87927be520d92bda3f846bed656633eb77e07bec513a5bd7b2e443ec05686bd28b8b53df41d66bd572c753eaad46d3e98bc6a3b"
            "df1e233eeaf291beed32b43c26aea43e67f464be7c4c9d3e8c99513e5a4dce3e63abee3c37401bbeb7e3fabe28c9d73d91b71abf4c182abc"
            "c420e4be686c7e3d56d2f5bd5ab50b3f9329223e76cc0abe513c143e0d97b4bd95aa66bec4f6343d53eb33bc6897dfbca40187bea786e13d"
            "12f4393ed56230bdbb4be53d677f0c3ef597383e16a4333c05c4a0bce37db7bd4e3b363d837e2fbe2053b43d71e9a8bd7d556c3db7dafcbd"
            "cafdc2bc21ac43bedc04c2bcd862f0bdd74e573e0414473d4fb546bd273aefbed55dc33d79b7533eb3f17a3dff6049be3b4847be1bb65c3e"
            "98703e3e880f94be659051be7888edbda58a27bdcff3b43d9964c9bd9b21ecbdae1780bbb41d513d11843e3eb163ecbd9c28913d1cb55bbe"
            "71fc04bb6c5501bd152b19bea68ca93c63f708be43b722bd18c3443e06e8ce3c508c463d46d50ebe1cdebd3d5f0796bc5cd8c2bde7315b3e"
            "130dad3d459156be3fb3febc614f87bd5284243eb76d0e3d9aa389bea58072bd84625fbd6fdc763c91d5edbd61165b3e6662283dbcba6dbe"
            "7d64c93d391034be4afd163e5ea550bee5e5813cdcc472becfbccb3a701e363e5f81663edcf3953dca37fa3d86517d3d244444be54d6873e"
            "87ba99bcf805f8bdbd8457bec650173dce9e7b3e06d3943e9bd6d3bd8cb223be75c0efbdae7f333e73b7653dfe4f20bd2b6e6cbdcd3688bd"
            "83c181be6be5d7be0aa488bd8bdb053d689736bd83015d3e5d309c3e85386a3d4dd4093ebd2336be355a3ebce3362e3cac3cc43d7d78c2be"
            "1479143edef21a3dd88c49be58e352bd827a4ebe05c5e73d4f791c3eb53cc9beb63619be6bf734bdee868fbe256e953e1fe12e3ef288e83d"
            "7a5809be9f96e53dbbfcb53e91a49dbdfbe5253ed234683d4e3625bd8fe47b3e9760093e34ba02be0dc3cabd2e170ebd771ed6bdd5259dbe"
            "93a5a33cce7357bd02a9f83cfc9a4b3a055490bd756003be2582f8bd644e023e4a6b563dc989f1bde8f378bd9404553d8cc5b23da66807be"
            "4952903e61a0723d1b6b013e2e3c9cbef64e4d3d5ee9cbbe0e2f8fbe4502323eb7f6543ef68b21bc72e1a93c88dd0a3ec7a082be438e433e"
            "d62912beef610f3ee3600b3eedbf3c3e65ecf83ddb9185be2e72343c25814b3db3841b3e9ab687be297142beda8888be25a510bfdb89ba3d"
            "a109663e599704bf7855c63df7aa793eb4ad40bbe960b43e445637bb41af4b3e7008983cee47093d0c3c303ef6b0cb3c56a815bda7a7593e"
            "687a41be693d6b3e80ca83bd98f9b13e96b97e3b1d6c61bd6bb0cfbdf1f42e3c8fb7803df51408be8dbe81be61d842be81f494be5d928ebd"
            "3d13823eac84b1be775844bdd2ea473def4125beb9e2c33d2fc336beed63503e40e800bdb6d3993de27ddcbccee17f3d64a0c1bd4b19e73c"
            "fb45383e3d27e2bde2ae7abea67753be0048523da5e581bef80c07be07e04bbe10b72cbe7dcf093ee611093daf755bbdc211453eed7afcbd"
            "afed463e45efe23e280c62be5af8d5bdb78c6b3ed4c716bd39b9903c62b712be38ac3dbe9fd36fbe56eb453d0d7dd1be49bddfbd3b18533e"
            "b7bc953cff3805bec4ca7bbda3a81abc776703be4c270d3ce60a0ebe9295263de439853caee5acbd937b0d3ecf08803c6ae7a73d6029143d"
            "aa3118be68bd36bdf5400abd88808bbb1ffcedbdea988c3e8f37053e143a84bd98c37f3c49f0843aea6f893cb4d32dbb36fa08be579b0bbb"
            "1092acbdd56806bfb410d5bebd9d64be83303dbdc8e0213dcbfa813e78b15c3d4957c43cfc71923efb9040be956c413db69e10bedd8d6cbd"
            "e120c53dc7e0383c1be31cbeb31d023e806f31be480b2e3edecdc0bdae405bbe2bd5963e74ac99befaac08bbf1efea3b328a213eb3fa22bd"
            "04a4fc3c19e425be6774b1be667fd3bd497276bd1ebba63aad7cc33c2c4303becd388d3da37b963d2c15453dd5fd2e3d864e85bda778e7bd"
            "23fb39beb2ebfa3dba4fa63d657c3cbd8db59c3c886b3e3d88beb8bcea31efbbcb99cabdcbcdb23d4001623c9077133e9ac708bde5df83bb"
            "bac89e3eafa5f53dd33c88bd75db79bdcc3a67bb40270bbc9f7f28bdb5751e3daeb034be3c156c3d6ba69c3c6cf88a3ec94ba5bd119d0b3e"
            "3cdb5fbe52325fbd8a1d46bdafc43c3d5e79813df98811bd5b82f63c2e9f6d3ee6a4c3bd423e31bed15fafbdd1b568bd1758833e5c85c13d"
            "678f9f3d619473bd62ce7cbdecc1d4bdf8c92ebe9cbcfcbcb63056bccf214dbe4c38223c68c1fdbd500b9e3dede47e3d06647fbd50139a3c"
            "f278183e62d105be0fe1d13d4e08583d4729823ede95b8bd0962adbdb38d18bb3c4baabccb8f043e1613163e96b1c33d0cd3033e203098bd"
            "5ae89f3d650675be06597cbea444b43de7559f3db404593d878f1e3dabe2033e5ab1083dfce51ebe643693bd946b553effaa67bd149225bd"
            "0154623cc0e8bdbef003073e967946bd8a0a6b3ee3b6283de03ccfbdd8baa1be6775433d1a8e0ebe1cd1773d23485eba1f7ebcbd820ef8bd"
            "728ae2bc9b883dbe9ad782bd407638bb6c4564bcccb2023ecf61463e811fa73d0508953dfb3c4bbd3c6822bd451ac9bc9eaf0d3ec39d603e"
            "c6ebd83dda1ec23d1bac2c3ead7849bd9680063d408572be779b80bdf90781bea9c319be76ce773dccbc6abd37a24e3e6488e7bd44ba31bd"
        ),
        "<f4",
    ).reshape((57, 28)),
    np.frombuffer(
        bytes.fromhex(
            "7c1d763c8531793d095bae3dd0cf71be365b96bc1db892bef23e0a3e9a3b113e2c52a9bc459590bedb1425bebf5a823bd005153e3cad33be"
            "3d78c13d5048043d451322be2884cdbe971228bdcda0d7be6704d5beac79933d2724e83da2a7c43dc40ba53c55022dbd6381c0befb17cc3d"
        ),
        "<f4",
    ).reshape((28,)),
    np.frombuffer(
        bytes.fromhex(
            "366539be4a81c3bc86538c3d93c2593efbc8dc3cceb31dbc5656823cd3a199bddef1bbbe51d1f1bd2266cf3de88dd6bdd0ea1c3c5bbd6a3d"
            "07c977bd0134a6bd044e90be455e37be95b7fabe4238053d97ee30be4749cdbd99e2c0bd6bd0883ddafecdbe26f35ebd81095fbea4659c3b"
            "d8672b3d021128bf02209a3c8a53abbded303dbddc03c6bd842568becc9f81bee71034bd6b897b3d02ad14bd2999113e057a293daa9ddb3c"
            "b2b00abe0d42283e9178e2bd8ca5ecbac63dd8be558350bdee9127bce741aabdf28783bd0d937b3de2d93dbfceddd9bdf113363db65999bd"
            "6972e2bdfd1b413dad556b3dd12b063ed5d818bc349356beffadd3bcdbd9393d2232dcbb0579babdde78943d9b7dd7bee5380f3d7b6d163e"
            "717d94bda5409bbd46613cbe128795be3d2c32bd5dc8e6bdc6db053cc3b8d83dc0835a3d5d7e853dbe590e3e2703753d10ac1e3edf8d51bd"
            "84bd903d5baa713d3f19e43c84a7febcba75593e4b6e26bcf149913e66e4ea3db4a6e73c0994f5bdc47d943c857addbd325695bd604e85be"
            "7e1625bd0041e33e3bfe3b3c62bdd3bd7aa02ebd4982c63cab516f3db2ab85bd30c071bd1194b93d65c23e3c29415abd04fa103d56e4453e"
            "53f7a1bdd3e7d83df9dcbf3de9e2823da5c2e23be5984fbd1aac9dbeb9c8b63dd950693e24d991bbad0411be6b807cbdfcf812be10aa28be"
            "771c193ed4d2a43d2e4ebabd0097ea3d31df903daacdc73c0e25cb3c40f9f23d7e27e33c8075e43ec7fd45be4f03653de5b642bd8fc98c3d"
            "e058263e5acc4c3d0260963d54fdda3dd7bc80bd476bad3c50336ebe3b06433e4577b23da1ee6a3e58d66e3ca5867e3d2c904c3de6db293e"
            "2ab4d6bd4bd4293ee0dfd23d9317963e799e27beb1cc45bea4338f3d6bf514be45c12f3e9704c5bec42bb93b238179bcc4aad23ce4f25ebd"
            "54c8293e8739b53dcccf73bdf5decbbdc8c5393e60be1f3d0b45f2bd5a6114beb5e04cbc7dfb053d54ae1d3e3af04d3d7026a0bdf71ae0bd"
            "194e5cbdfedbccbd7bdaabbd37cd30be0c67183e0224d7bb24843dbe9ddd8c3dd5715a3e3782cd3d1bfde7bdf879463d62e83c3d45d5bbbe"
            "742c86bd50f0c13c1278e4bc192b423e84b4c5bd3970c8bd71da04bea6664dbee5347fbe4ade1ebea6cefdbdf74f4fbe1366363e03ec24bd"
            "6e4d00bd55a6d9bc65e7ecbde3af45be9acd90bb0b459dbed23a813dacab703ce33b263d32557cbd06c979be1657903ebb37483ea2e03ebe"
            "3d652ebe6df8043e47688dbe032049be60c8e0bd11c93bbe214e4dbe0ae2c1bd3f7c663e67c6dbbdfc2c713dd1c1933da134a3be1495813c"
            "b9b10a3eab86d6bd42cb91be3308ee3c174ccebe3b7e6bbe4910223ed00721bb47f797bde798673dd1f66e3ed2fc9bbe4fa5b6bef27500be"
            "5890883e217be7be18a480beb933eebd97ec11be900c1abe9b8726bd7fcc26bdc3a9dfbd5711b83bb99d4b3beb9382becbb3ff3dc16318be"
            "2dbdf9bd0691553b8f30053df5e3b63c437cce3d586ac43d12324d3b960da3bdb4c4643da2809abd23ba02be36fc433d1d046bbeb17438be"
            "35104cbce59f19bde05907beff6aae3dfc7c8bbda7dab2be1af28bbe0133aa3dea4280bd3aa99d3e055f813c2445003e27154bbe2c00c0bd"
            "1772f6bc4e98293b9f0ccc3d58184dbdd4c60abddc8bfabda6d7ff3a66d34abed6198ebe6c12f1bd22662a3e0a2feb3ca62ab33d45cb193c"
            "096098bd691aa13d2e8d0fbe571bdcbd21cef23dbcafd8bd90183abe32404dbe8054183e0e47d0bd5cea653b0632083e193001be17740a3e"
            "fe37b5becf77adbec4419d3d07dcc2be5017aabe3c82ec3c5fe4473cb42360be3777ec3c2586ccbeec7edcbec1e8dfbe1147bfbe3d59e3be"
            "d4b462bd940e54bcbdf4413d697081be5826623e3b19ffbefeb7183ec83e183e938afdbdd73daf3d4b1269bde462ffbc807a9e3ea278503e"
            "3d192d3e2bf082be843bedbe31d89fbd6dedce3c5c0543be0846843d91c445be484bae3b5d0a5a3b7269ecbd9c0595bd9991dbbdcd75de3d"
            "648891be4cdf793db223d9bb18b604bb9988a5bd761e82bc92e9b93cd9a98ebd18dc42be60a35dbd92ad0bbe1d62e5bd65d058bd504ff3bc"
            "970a92be4c8ba3bcad143a3d5112b03c96ba023ef7940bbd8ef1d0bd165c12bd16a26f3cda67523e7a9792bdd26c163e7385a83c3773353e"
            "5cec9f3df916f9bd1ab710be9e8f3cbc43e3b13b8f19e4bc4ae95e3e98a71b3ef74fc6bde6dfe9bd05a5c3be60855cbe23288c3d4d2b063d"
            "1617c4ba1d89a0bd7846b9bdc8f3553d61d9a9be7ccf2b3e3732bb3dc47113bfb7ad33be063bce3ddddf743cb2319dbe01a93dbe2c81d5be"
            "73d5673d7e9b7e3de6a712bd950e3f3e3fc0043db29c1c3d0fc1443e64079c3d376390bd460f6c3d7372bbbe62a066be7903553e75c0bd3d"
            "1c1f21be79a70d3e3ef49cbea0edfdbd2eb1613deb31de3c5facd5beea81d8bd3bb28c3e8656213e76feed3d09c08fbeb63d293dbdae0e3e"
            "d63e053ccbb734bea4e3be3dc7fda03c612fff3d9abf823e868fe93d7c7c4abee44b94bd41210b3d7cb6a73c60ab2e3eed99a13eb74d8c3e"
            "a8d7343efd4b6f3ea11482bd1323c43d99ec98bd23e43abdfa2a43be5c07683ef58b75bd9a7ed3bd7901933ef35f003e7d64813e2ed428be"
            "4a5f223e97a31dbfa0e438be028c003d52f2663ec0d1933d98d2133e9e6330bd7636a03dfe896abd92d46bbe02f4783e1fb267bdbed5bc3d"
            "005ba7b8a660913dd3ea813e1266f43d823425be19cd26be26a2213e67986f3d0c98cf3c9364b63d321dbbbe6bdb6fbd82ec59be1db6d8bb"
            "25a5c53d96b4d43ce2fc15bd13b011bd9f8770be48dea23d132ee03d1579733ef3da8cbca45639bde842a3bda23b10be13a016bee65722bc"
            "7e551ebea5935e3dc12b8fbe70a6233db4a62bba0a2b36becb0f873c902182be907300bd5565e23d61d4cabd5f8e41beb59cf5be0ec92ebd"
            "89490abc85e70cbe19b0ac3da598c8bdfa169fbd04d6f43d28eab13cdcb6103e03f0e83d472852bf35e63bbef0d157bbe67c49bd438443be"
            "b855eabd2c6c15bdcbdf54be8bc78dbe95bfb5bdabb1e5bc386c8c3e93d8cf3d8b606d3deaa139bd59d158be0fe26abdf915a7bef9cd74be"
            "9dbc8ebd5449f13b0fd71bbedb3c653e48c7febe9513a9bd309a50be65510a3e569e91bd7ec67a3ecf168dbdcd600d3b7a3644bdcce219be"
            "085ebb3c551112be87f4d5bd9ba21abe9785e5be2acb68be50db1ebe4fcfbabee49bd0be41a4cc3d6feffa3d80df11be1df024bd99da96be"
            "29ae1fbf8e6106bf621972bec2d29bbeae93943cc19ba8bd808a3cbdbb028bbdae9213be991f0dbf9525853d09685dbd8c1809bd46918d3d"
            "cad342be71f95e3d88db41bd74bcd93d05013e3c3fb77fbe57470fbf400a123eeab4443c9aa495be513f2d3d3b78a8bceb5c4cbe0f908fbd"
            "a717643d2942a0be0dbc143c0b4d3ebdd6ae00bf81b3213db3cb033c41ab86bcc176ecbd274c27bd507bef3c8e316bbea82f83bdaab06bbc"
            "b8730fbdc4a5f93dfbd5343ed0c61fbe48771bbfb8d054be0b13253ed8c90cbe4bd306beb4b5b8be11352dbe8323973d79d198be62c3ecbe"
            "054630be049cdbbe4b6990be10ff22bc53abd7bd3ac126bee4179c3b5aa1e5bebc67cebd9e2ae9befa77b9be1e5e8bbe405dcf3c870671bd"
            "b32ca1bc4950debd2b4031be1bf3c4be802c8b3c1eaa303e27e181bef9fc373cbaa9273ca7e0be3d7d4552bc4f7492bde720fb3dd0d65dbd"
            "50f8d3be5298b93dcd695cbdc7bdc4be0d65d13cf856d2bca153b1bd47d0dfba92dd213da30249bda4ec0dbdd915053eeab7ffbe409388bb"
            "ff32553eaca28bbd3259a43c9bfee3bd6cb207bd9b5affbd499e24be0cd72fbe85fe36bdec76093e21d7fe3d6b08fd3dff69cdbdfce4a43c"
            "4b1e0d3e2411c8bd3602b33cd851dcbd454870bdb655c53cd48ae2bd37c979bee5568abd17109fbd9e8af2bc8b9036bed4d782bd364998bd"
            "894929be6ef996be101f84bdb56f1abe608ae13c97bb0dbe4cc4f63c4458e7bd9761bdbdca5114be023109bde4f513be7fb30a3d04e3e3bb"
            "f05de93d4d5e25bd109a77beb67a8c3ed6d8ed3ce561bdbd46ae79bdb192483e9e7b0dbe41bf3fbd0f376dbde0bda0be4cb68fbd6534a3be"
            "56fb873b9eb1be3de2142ebea11d4bbedacf32be7c24d5bd9c9103be030060bd66c3bb3c5ae5e4bdda6d86bd18bc17bd26f162bd15c802bd"
            "1b1c263cb66e2dbca20c9f3da2d527bd12f339bd1e5c923e68e68e3e5d8e6c3bc0b94abe3be2213e2dff96bd4e492d3ea27850be604474be"
            "eecedf3d70005ebd75f00dbdb238e83d82c4d8bd031426be334a02bec8622abd5cebb63d1a282a3d4a507ebdd3f813bfcca0a83daf692e3e"
            "6f378abd8abfdabd60ac78b99c8d9dbd10c73fbd12c08ebde26e1b3dc0cbae3ef9079dbc95d6b63b8ac13ebe6e963f3e105edbbd2a8f73bd"
            "b9e16abd664d98bdb25f2ebe818e2d3ecaae3e3ea5d2f2bee66e8c3db2aa9fbd62d083bd636805beeadaa33ef99e46bb93d747bdf28fa8bd"
            "7dc522be37cd0dbe1a9bb5bd2c153abd0e55d9bc0c1ea63ce415353dcb265e3e76c414be2b514fbd8b6848bda435913c7aa45c3d4b07213e"
            "1bd79dbef4e4623c844d853d7fb759bde70e213edd8f7abe0fa225be3160463c71210a3d9f3ababea2bcd1bd69da41befab742bcbbfa1fbd"
            "cef44bbea1a76c3d694bc23b3cac0abfb2a823be865a93be32fc91bd7b0c1abe0b7c873d467e2cbd0baf9a3d8081c1bdc76eeabcc68cfe3d"
            "7abc95be1098d13bbbe7013d5685a2bdd995c4bb28d6f3bc5f61d13cd2cbadbe808692b8348ac1bd5bdbccbc6969393e586e9abe92749d3c"
            "d91d22bd118bde3d9a8b2e3c7871143d01ca16be315076be8146bd3d8e0bb9bbee81b63c7b415dbc59f9d0bc93e1dc3df90d8c3d2ffa0ebe"
            "cc972cbe842d4fbd42f2fd3d22dec5bd49cd67bc065307bcac12d03da4a0aebd2541303e4f519f3da874febc574c0b3e8d2d98bc629888bc"
            "7de258bec9ba023e1732d83df4f0f63e94f891befd7284be68b7afbd9cc0dbbdd92968befd3ac0bd43e1e1bdcb584dbea4363b3dd9ad9dbd"
            "0cc84a3edde8dabd6dbad3bdf8e1eebd8f7d2cbe3d81e8bd4e2dd33ea8d7a1bd456fd5bdfdd4883eb3a619be62b2073d697ca6bd3bcf1cbe"
            "82497dbefb6e753e0259fe3d0609dc3def94b6bd24ee8fbece5edbbe1558e9beeba6193c85d1c43d54ca1cbe4165cbbc3b310bbdcdb2bb3d"
            "d2a216be75d46cbe46fa4bbe6c14863c4b20ecbd0a26a1bd72ce613efc2ae23dcebfd03d2bcc013da2d438be47e68ebc922e62be9d7d86bd"
            "34b85dbcba3369bce7d2d83ef5f96cbd9b0d213eb49b5ebd302319beaddb243e21e9043bb22c81be54c9af3d5a32cabddd00f2bd674a4b3e"
            "a4f71abd167af5bdadff363e718a863d9eac53bed934ed3de3f675bd09f8b73c23c31a3e28d8cc3e2b753f3d2b8ec5bd5fd5303ddae511be"
            "91f6a63de588413edab1b43d64737cbd033a773ea75905bc8669d0bd709024bd189a97bdefae50beeba7153d3a71b73d2bb43abc15cf2abd"
            "3db6073b219988be157c96bd9fa8743bdfe285bd70feb5bda6dd843d28600cbe658078be39f979bc9af14bbd831ea03d09ff48bdfd05cc3d"
            "29f2e6bc63dd38bdfae434bdf165503ecc1f093e9d9c943d3fdcb33cc053613d608daa3d435a35be02a8d93d150b15bdc4490dbe400cfebc"
            "bce2203ea8a13c3ead7d963bd59a9bbdaf35863bbb9565bde6d9a4bd6e98d13d07488ebdbec963be6bc8f3bce98b4ebee05f3dbcac4bd3be"
            "ec4534bed95d86be46bd05be2c1605be061c693ca98909bd6d347abd403a12be5260463d949de8be7145263e989c2f3e47f62bbd0ed7913d"
            "62ec5cbd8273f7bdb7bb3abe9e89173e8e9c443b433949bd0b2cb1be44b7b2bee92902be6d651b3d2dac25bea0da41bebf9db53dca9a303d"
            "d9310dbe33e6d3bd4daf6ebd56e55e3d9be389bec92f40bd5bee7e3dd4f185bd525e99be58e663be420d34bea17b373db758eabba873ae3d"
            "437206be646622bcd9b6003e0da822bd9b4f12be779ee53d6337f13dc2a180bbd8d7a0bd703281be362c9e3d8593f4bcebd8603e80dda1be"
            "21c7a2bc675076be9029283e2293383e7cdf01bd0859b73df852fdbdf37cf5befad330be264b67be69c0d3bdb9158abe7dd02a3efff90f3d"
            "7d9e39bcbb0e98bdf726d2bd5c0b48be8a35123eeaacc33d1ddce93d856cbc3c1f99c2bd1bdfb93db7d350be95fe3c3e2f6ad93c7d5d42be"
            "0c755fbeb0f4a63e50b1cdbdb2753dbecd0eab3a1b5c953b69fc02be7594bbbd8339d53c5c5106bec9560f3e4607a8be95ab90be58e5813d"
            "29d2ce3c6e775a3dece739bef28975be9e29dcbe17447dbec94b3a3e3a9539be32ca4e3cfcb5993c52fa263efcb2353ef9e3acbd18b8b6be"
            "ccbacb3d4c3ec73dea1b95be6f295cbe8726cbbd80c2013e549475be2af7c4be9ef558beeabf21bd75539dbc6da091bc79eefbbb3eabc83c"
            "14c1373de363c2be72bc16be5ec2b6be14bab4bd4b1b05be492122bda725713d1dbd1d3e1a7617be493a033ea6d57dbe758f55be7d1072be"
            "a78e3bbde271753d2edc8d3d6bfe12be60bbaebdfff7f13c0c5c043e51f846bebf9a78be43cf9a3d33d8a2bd885d333cab6294bde2e456be"
            "6660633d682502bd08798c3c608536beb545063d9835553d2c0425be5f1a023e6e1e27be11c40abe1b4e843d018186bdb2a295be150928be"
            "2338b83d418961becdc578bee060513a135f663d3c961bbe3c0dc0bea73616bd0fd0853d45a4a93dd5210fbdb10293bc0b1944be929761be"
            "91f75dbe485de7beb44f2dbe5d30c8bee3d552bd5aa0a43c52c213bd5cee85be1ee738bd535e15bff63604beac39a0be2f7087beb54f51be"
            "3422003d2b791fbd443e27bcc93491be7ee8aebcd209a1beecb296be6ae760be631a1cbde87402be551b91bc8716923dbc9a3fbebc9548be"
            "cc084dbcff936bbe6ac0babe74f82e3e91189e3c00e164bd6236c53d28ce96bd4bede43c4af742bcc4c495bd3b3632be0ed6ce3da85829be"
            "dfe065be9954d83c4d79e8bde9194abe94c207be8fabf9bd082a84bdf3be7cbe9b20debd1e9e58bed73ede3d1426d7bc18b4be3c07e7b33e"
            "c2c1e6beb4b840be1a5e593ee34c6fbd5cc630be285937be2eff65bdad1a8bbe8ddf03bec7a1d0be8c9b98bd856623be3857233d668637bd"
            "24f8df3cbf54d6bc1c0f443cccb83ebe19b08cbdb55618be1158a5beaeef88bdf0e2293ed1c35bbc3f625dbdf9a61fbe2f2d83bd7f99b0be"
            "5974263e2511673deda11cbd96042d3d13d8a23c59ba34bb7682c4bde7ceaebbc8d7a0bd9cdb87bc0be8afbd0f58063d00c7ec3c74a637bd"
            "666c3fbe4576ecbd19e85fbe7b3c92bd1be73abb4b44e8bd626c943d0c70683df5e7c7bdbf823a3e95f18a3c4e671ebec24a69be0e6c36bd"
            "e1f35abef319a6bd8e7ef1bd83dfc23c0345aabd41e1323e5451553c17d8053d2c002bbef7d8f4bb4d45893e696359bda6d0a33d01f576be"
            "b825b9bd0f5c403e6611123e0409763ee530f03db09e33bcacbbb3bc1d5276bde008903b443f10be08ce1fbecaf2be3ea5cf1d3dfb16463e"
            "0ba0c43dbffc9a3da66204be954cc3bdba09a13cc1bb6dbda6960a3e87fed63da86fd63d66ae223ed7e3913efaadd4ba7a2393be491138bf"
            "d124483eb0d041be677f76bd3c04ee3d9581543c74fd49beb227a7bdcb1c15bffb57903dece4dabdaf51023ecd7fb9bd0ec8723d9abce8bc"
            "220299beb9de38be8b0a53bb0205063d011833bd4da1ba3db4e4f83da1fc983e40a5813e73efacbd0a615e3e6597f8bb0c47c5be2edab43d"
            "56cb8fbeca9fa0bd1dacdb3da9e7ebbd8dea83bee2dba5befba6d53df53aca3e5d21ec3c3ca09e3a1b46e3bd81e4d13e6c29ffbd1423fa3d"
            "531f3d3d64abe43c45e39cbe68cba9bd001dfebd38c5ae3bca13acbcbc18f43d1ea73e3d6b0cda3df270fabc2d11fabde25706bedafa55bd"
            "2f6e303c7c0b03bc8f0cbf3ca9c9b1bd9db98dbdfe43b43d4b46983cbf981bbec3dc393d39d1353e4ea43ebe6159dd3deb178c3e7d8683bd"
            "8b777abef0a58e3e809d0b3cbdf21bbeb1648a3c2b3c20bd9d8ed83d6072b03e8aa2d9bda580b03d8262443cea3e0cbedb9f05be46a47cbe"
            "e633053e52f785bdd5afa23edab7693e984296bcdc1da4bd19b890be5bfc06be4314a53d86aa34be66ad443e1c81353d18515e3d450fc8bd"
            "868139be49875b3ddaa201bd4084773d53ec503e57dd5a3c3496143ece11263e5869513d7e25a8be9f6cb7be688b35bef33f1c3e0edf903d"
            "4d62cf3c629921be5da0293e1652b8bb56c2543d8740efbd1dc38a3d2b80053c2845243e35d2fd3d66bf4a3c5dccbc3d3907933d4a19973d"
            "fae3c83cd2f0d7bd013d363e70aa3ebd55b914bc026966bcfe59dc3db1652abeb72f40beec20173d134a16bdccf8e2bccbb015be2ad9fb3d"
            "56401abec546633ea80da0bd115bc6bcfa05d73dcb6701bd35b594bde6618c3d0640963da8b0443eca65813d01c9163e554101be06af53be"
            "3cd2aabd6f4d2b3e4060dc3cc0b168bec93a8abd5645f1bddff1a0be1755823aa6d2923dccf6983d150552be7f160bbe57b903bf5db489bd"
            "89f173bd3f4d45beca2fb3bebbfb6fbdad293bbdc92365be43349d3dbbc185bd133f4abff5b2f4bd01f84dbcec448abef6fc08bd2715e63b"
            "b2f4083e8eab15be1d5abcbd6c4887bebe67b2bc1151e73dbf33a0bdd91ebf3de5f7e5bdc02d94bdc71535bcc635b0bd9b157cbc4918fcbc"
            "0c57e9bedf38bd3e77482ebed9c164be02268ebee0204fbe2bac183b723b483d2d4e84bd7c1984bd328418bed3ed883da6c5e1be84bf82bc"
            "9e759b3de329d1bba7ba763d269b04bd04354f3d200d2c3e89ca123e4dbdbbbdd35a7cbe38f080bdc883f53d342e6cbe9fc122be916be73d"
            "0f7bcd3db252c6bcae26ccbc43742ebe913f0abed99ecf3daab2b5bebbcffebb54eb8ebed8d3a2be7cf294be916fee3db56a40bebb75863c"
            "b3b87cbca22a40bee8ac06be96c49cbeb19981be0bdb43bff90475bd3e2bd3bcf480313bf40a91bd246decbc74850ebf212953bc024e6ebd"
            "6181b2bd80dea83d7418813c0cf32bbe7a971f3ebb2cd2bb0a421cbe609313bdd3a010bfe648ae3e219b14bca8a9a2bc366d353d4da71ebd"
            "5a61e9bd8b5721be882ff83de6a998bd4e5654bb8fe152be26762fbfb432313d70e777bddcdf73bd4bb6113eb887b53d3d4088bd7b0294be"
            "318b1f3c70c371be6e680d3ddbfbb8bd03caacbd6ed1933d3afaebbe531c83bec269383e565aa93dfd5713bf5a7a073e23af923d43d3e3bd"
            "cab3b63dfbcef8be078ebc3ce76cb83d6ccd59be5d6d27bdd689f63df7d631bd1a62bf3c4b53aebe5659c5bd8fb1b8bdcca357beaf1603be"
            "49c5013e421b1d3cae041ebe10b00dbe32deffbdc645c8bd4454e63d2afcc0bceed984bce7fb113cb21947bd8284dfbabf3774bcffaa4bbe"
            "84d8243e599d7bbe52db3abdb1fd3bbdce7f70be22df4a3f51d168bcb49d85bd520f2bbdfa9137bd09a1873ef1cd1c3d2ef230bd71a0923d"
            "7f4f31be8fcdf7bc5310723daa2488bc500774bec1d8d73da6597fbeb88202bc919b913cbd277abd8345afbd1982ac3d61eafe3df468bbbd"
            "b2450ebffe40d73df350153d797a6dbe4a2d6ebee1a077bddf40bd3d8a083f3d0987f83d9346763eeef83d3ec0c52b3e01cf54bcec9bb4bc"
            "44907ebed5d1513b3c6d33be1fc48c3ea257e4bb7287b4bc9239593e56fd8b3ec1279cbd14b049bdccff62bd5e6e80bc6d90d6bd6063af3e"
            "9844c4bb8331033e2aa50ebebdf4f53c744fd3bd89a90dbefda9a1bd59118d3e4a60b53c12ea753ea3a5c43dd35e85bd8a9e6bbe433c05bf"
            "527339beba5f61bed1e5bdbdf10d73bd24d725be973468becfb0a6be5a55b0bd8a20823e2ea3a7bde1da2cbfe6e516bc77470f3d331a293e"
            "9ad88b3e50cbd63c6d9b08be8f5d293d7a8f0abed6b3e93cb8a6f4bd198c76bdb5c0193ee944a0be85e409bd5c9406bf5537ee3c23b5eb3d"
            "e2cfa2bdbcd5843e971f363e321c233e633516bd5466383b4e70aebb1a8b1bbbf724d5be94df20be21518a3d154ad1bd3dae29bd694d263d"
            "b26688bdceefd6bdf57444be2edfb1bd5efa0cbf4a81883d95ff5dbdd822383c9aafc03d6bc01f3e5339babec55dcabd111910bd97c981bd"
            "4d3702bdcf4425beb8487dbb01777fbcdf9841bd09a2a43c0333c3be838cc0be020ba1bce92bf7bcd767d0bda1cffa3d1deca53b1c122a3e"
            "139837be6e85403e21cd2abe6519503d3cf1a0bed8882e3e667e15be331286bd63cdf4bccd11f83d2ed3cebeabe429be88ace3bd868c11be"
            "dcd678bc3bfd9f3ae255043d9192083ec613e8bdc549b3bd411dbe3cafff3bbd908feebd7f128a3ed6deaebac5b6d3bd32f1693b57be973d"
            "d567b13d39780bbe1e4276be1883debb35e7bbbd77f3f83c5beb893e9afd503c7bdc023e322e323df5f0873e5e1da7bed32ccf3dfa0c2cbe"
            "3bd83cbeb694293d0fb5d73c8fde46bdc9bc963e4a7ce8bd39f3863d4ae3213eb56bcbbcd61936be7ebef33c063ababd62bb8c3e6ac603be"
            "00ed1e3da5492d3d14039ebe32fa04bef6c13cbe52cb86bda86af53b1220c63df3e992be3519273ef8c7a23ef7ca8fbe18b5c8bec9e40d3e"
            "e4891dbbffe8c03dd493c53c4d279c3d61e012be893ca7bd4b15f73cd4e2b7bd476234bda7ae843d097614bee23f33bccf2884bda43793bd"
            "08ac033e0010d4bc37a28cbd3cefe93e96df853dd9e8ae3d59db943cff13113e1a394b3ddf19d53d88dd81bd6f5a33bea172d63d6f028d3b"
            "9abe223ec5eb3b3d54b7da3cced588bc13c48c3cc0274b3ed569e9bd4af61fbda970a23dce7d453ecb98cabbca46953ddc110d3cff01093e"
            "71e3083f31c962be2038ba3d0839863e91e63bbdbb0b07be8b02493eac1321bedee8513e677fe83d6ee174be9e86aa3cbd7da8bdf641cbbd"
            "31cc993df328ec3d7212133e2633ec3d615aa63e1d042a3ed92fc33d953b38be349406bd4697fd3d032d3d3ede4664bd367266bdc9a887bc"
            "39a542bdb58048bdbbe2bdbee1e288bcefb1603cf8ac303ed7eda23cd1d1b33ce1792c3df0c661bd37e5f7bd1836d53caa7401bdfd6d1bbe"
            "554040bd5b56733e3c103bbe7193a03eda37ecbd99d5423dc5028bbe62c1743c620aa9be73ce683dd0800bbd55bc7ebef0c17c3e8f184c3e"
            "9ba55bbb49006abc33133d3e91c3dbbd2a9af13c95ca31be2002c53e6187a4bc85f8c33dd7ef15bd117ae5be78c45abe1239743ea94a70bd"
            "7608b1bead5e03be8f0a9abe8ae8c5bebf6516be766e0fbe7acf0ebe8a8d00be04dc093e1141ecbee335d93d8be4b8bd636bbabe2407363e"
            "8005e3bb5878f63d7bd7a5be85a7433db6c15abeaec795be65c3813c1a9c7f3e7696933d368d48bc5922633dd9ac86be003f55bddbab8abe"
            "854cbf3d23b0bfbeeeec32be1f5b06bede5827bdb30da0be5d6bce3db5be0cbd013d50be75b640bda73f71bd2dc88abe2be10fbda81e513e"
            "e0a894bda5f4ddbd3e694bbdb6ca1abd40a8923cf42a0e3e8ebe843d97295abe20fcaabcd361a23c4e1fbbbe061fbd3de6132abe14b9013d"
            "9ad2383d08f278be7ef364be0629b03d3b2b9ebaf2622dbd05d1d8bdcbac833ca4dd153daa761dbde6fdd33d9bc34c3c843e06be573080bd"
            "f0a0c83db2da823eb38c193dfe0bc43d00ba32be60762dbe276e573d062c4cbe6cd97bbe206addbd3278823d1aff413ecb7d653d3f90553d"
            "926b803df68598bc2e4c51be58fe113ec8df0f3e7c258ebdd65a843d345327be1776c5bd7eec33bee8feab3c3d4352bd0465713d3b4ec6bd"
            "2b2cc5bec814afbd54688dbd14be5dbe23919dbe0640fabcc50d0e3e573108befaacd0bd3a3f9bbe063101bf193b7ebe508081befc0493be"
            "771df2bc82a3bf3b1e78543e640e2fbed0debb3e62d9a6bed485cc3d17b3aabd041d823d464daf3cccd104be84ca163ce7b1993ea245823c"
            "783f753dac9252bddb1304bf9804403decb6073e93b313be04f4fabc15c31dbe5ecbfe3d755895bdc6a233be8da3ea3b8c941ebc552b713d"
            "5f6bd4bee6012c3ed84bcabd02c5153eaa216f3d6cfe47bd3a7d62bcc480dabda4b593bdcacf863d335a2fbddeacd9bd12fe39be7af4ccbd"
            "63350dbe0b11b83d7e018cbd6fda5f3ef504423d41b3ffbc68e5d3bd086fcdbd9bc01a3e2554843ef95a243cd58c293dc4d1933d550953be"
            "1a0740bef3380a3e63b93bbe0c918dbdcc42743b14e1483d0e7e443e4da3af3d267ccfbdfc8938be0ed75bbe2c3952be61f980be59c4be3d"
            "9f91de3d5eb6053d0195b8be72ac5d3c762c00bf26ff973d5eb8083d2cf783be48f088bed633953de45aaa3df4bc4fbe4b7520bc8c7f05be"
            "fc4d923db82606befcdd23bda959ad3d737c63be4d8d81bbb3fe6bbe34d8143d2b4a773e51b207be1c5ed7bec83a71be3bc93f3e9eba7e3e"
            "86c4363d76ec953dad33e4bd006c3bbeee50c13dec2b8b3d7a167bbe3b1dd7bd8f49f43ca7ee033e36aa903c8704e5be7542063e46a64d3e"
            "b0670c3d709d38bdd0f2623e422b1fbca2b18bbc38ab2b3e0461203e90a7bdbd976501bea647acbdd741adbdc3be6d3cab13133e4b84493e"
            "23f152bdf827493e35adabbe3ab1a6bcffc3c8bd5e4be43da150dfbd73c08b3eddd8d43d4dbbdcbcc36462be6153763cfe87763ea6c094be"
            "c51eba3db85215be06b573bea8a5bb3c6c6d1e3e38db293ddd3bc13df4ae873c47a1dbbc1b2d483d896e3ebead3d0b3ef8574cbe3ce8e73d"
            "3f67b9be904fcc3ca422723edc5e6dbd6948313dfb465fbef471863dc066b63d95fd34bc49317c3d4cb928be60dd05bea80b8fbe5e7587bc"
            "7e80173d24e0163ec2c500be43013ebd40bf88bda7ec52bdc64a553e7465433e5999dfbc10fdb4be0ef27f3d2366d43d26aa6b3dfbbee03b"
            "20d3a83bc6c49bbe552fab3dbdc005bb5e6a563e57d138bc6eafdb3bd3de0ebe7898073e8f73baba068727bede8238be34282abfc015b33d"
            "c6d8813ef0ae7ebd27ce4f3e8a49303db477c2be4a6d283d2332773de8a7263de181e93d3de61bbf79964bbea514593e3aee173da7fe56be"
            "488f28be2137563e45f9073eef3b90bdc1cebdbc9dd4263d66a6e1b955fa2e3dacf11bbedd3dfbbd5bd639bde7c802be4de258beccc56fbe"
            "d2537f3d2b13833dafb9bebdc4f7183e8a03f5bdc8e13ebca17096bddaf1673b609e80be7db8703e201d86bd174adf3d5155e1bd504387be"
            "5ff52c3c7aced63c5512613c92ec48bebd4399be7eb0a43c0dd700be53e7a1bb21599dbe56e83b3ee34cf93d962f30be9277ddbc7854f7bd"
            "ba60acbee66cabbe288c46bed1b967be84d753bce8448b3d1ebf23be865cbbbd41f68ebd123185bef0cf083d9a0c3dbb52258c3de650013d"
            "66cbc83c8ea5b1bcb1b29f3db0422b3db0bf9e3d21a00cbd275b8abe1080d5bd3c2709bdc36803be686ed23d7549ad3dbda575bd1ba0b13d"
            "5e637a3d14dc87be10da763ddef686bceaef92be0fb0753e9fcdc4bd449f29bd67a298bd3a4592bc1b8a41bebdd014bee44801beee1df7bc"
            "0b4f373cbd8dd73df9ac543ddefeb3bd023debbee3c91fbee95f903ded78cbbbac35703cc04b36befae637be635d95bddfb958be124b60be"
            "77e8323ebeef21bedcf300bfd31d303eab62423e758e1fbee1c903bd83756fbed4c563beee0a7cbe7effbdbda51f4cbe9a5ee3bde9f8983c"
            "1daac33a2d8afebda5bba9bd3ac3a2bd03e7183e96b7e33d02b165beb5d7063decc92cbe16b9903dbb8d0d3e30bcfdbd3b4f963db484053b"
            "c954afbe1d99f9bd3d04913d5d1f91bece1c2a3d4cc70f3ebc21b93db467ca3dc3d5233eb640ccbd01f38c3b9e1757bd2a8e6cbe6d85a33d"
            "d3911c3ed695dd3d91d5173e20e5ac3d4719103c207fb8bdc8ab56becc0f2a3de3e129be4263543ed137373ddb18653e3bcde3bcf19fe3bc"
            "28e9a73d23b0a1bc2e4a03be70df26bde23dcd3a53b710be549bdbbcf3ecd7bd981cdcbcbd59273d11f62a3db63bacbee2b373bd5436383c"
            "094ea5bd89a46e3d4ecc8cbd03221c3d58ae9f3cd41a0fbd1298e3bc7a201bbe62f6c4bcf1cc2ebd273edbbbb11157bd3dd74d3e5fb6c63d"
            "6f121cbd000b1b3d5f9fcfbe6ddf183e6267a43dc5e0a0bd24d673bd0dc3913d57e3e3bcd3517bbdd97e18bd0edc18be4b20c4bddc7d4abe"
            "5f09053dd7149cbda9d394bed5f0bdbd59ff9f3d347a5f3c596aedbdcf68023e037ac6bd2c560d3d43f8383c59c65b3dcc6f07be3ef11c3e"
            "467e87bc678918bd9c50983cee35aebc99679b3d346a1b3e90029f3c0c33fb3c5dc086bed17e883e6f8910bdd5a9b13dd15914bec39a73be"
            "2656d73b4404b3bd564e0abe4a2f13bdee5f4cbefa3ec8bd467c44be48a59fbcdd5d723ea83e9bbd56ba12be41512fbf8426db3d8e6713bd"
            "0ee2c5bd1a026dbe9f9700be37774c3da15c3dbec5534abebea9a0bd1e0f563e0b8fadbaf50b03bd54ba87bed987b43d718c9fbdaaa58b3d"
            "4dc9b0bd3afaa6bdbb658bbea6ba00bd061ed13d47fc98be36f6f0bd68b009bd7599913ddf37753d3c77af3e96bec8bb305707be1a5637be"
            "d0fd68beb91b30bdd84752bed70edfbd3812febc59d0243e4e5e803d3a703c3ea38790bc6004fa3c72abf2bd325ea93de43a813d59ef1cbd"
            "81a619bee6447dbd7c3e1fbac49a743db04514be9e5cb3be47f635be8037553e5fcbb6bb7c2232be50a9a53dc622d4bd4aa56ebd4d2028be"
            "daeab4be039cfc3d5ef4b8bc0283febe77dbb43df696fe3dc014133cd50e8ebdde275d3e94f2b4bdd2354fbd7f981f3de8ec97bec988993d"
            "53577abe6fdb1abc46063d3e8ebaf1bd127a473ddff2383e3bd9213e982b5fbe166cd23d6733d83c01e61fbd417c193dd8e4d9be2f5d6b3e"
            "780edabdccff753d4294b43dd210493e9e6072be4df6d3bb4be9ad3c8fd8a9bdce28dfbd63d2383e2f0ae13d7343d43dac50213d00140ebc"
            "326fecbc415b9b3c8e9b03bcbe36bebd176440be836b163e0c95383e5be347bede78b93da06ab03a51f6ccbe203a3b3e62109dbcbfc23f3d"
            "2d1c17bef67d7bbd6052233e67f2c43d8f4821beef43d7bd15bd28be0f1d28bd612b7bbe49cc96bd93fd2abed513d0bde529763e702c3e3d"
            "ee31133d8dee563c951803bee379f0bcfff392be22c98abd447a2c3e07be16be181fad3d1e4b003e49cf8fbee83ac73d9b4adabc448059be"
            "ccf370bd26d81a3eaa5debbd5613c4bd123b14be38e813bef21fe3bd184e80be60a0acbd031993bdcee5053cb310e13d27db07bd52447d3d"
            "b0d5aebee581d2beaa28eabd4246093e5a76ee3c055bb33d4d945c3da727053e8f19463defb2da3da6e6f8bd5ce500beb8badcbda91754bd"
            "19bc0fbe77908f3c378cfd3dc2816ebe54fce83d6b6344be3c27a33c38fc833e71d97f3d4c81aebd4c1ba63dd9117cbe5c1045bd8726453d"
            "b2a99b3d226a8a3b422ecdbd4f0170bd7a289cbdaae6c83d78dc0b3d9bee993dc03f8b3e44597b3efe5cf93dce57803e80331e3b3cb876bd"
            "3dcb6abd3690443ec82dabbcfb6b0abe5eab0f3dd26c0fbd8eff223e96dcc6bd839915bef65347bec23edabd4c0eb63ddcb8173dad3ddd3c"
            "bf559c3e82c0abbd767297bdea4d9a3d3ca293bd1cb05cbe7c09713ea77c6c3d5d548bbe7201093daf9da43db0c7f13de675dfbe340a043e"
            "e811b73dc3cc7fbdc3ca473db9d7b83d8ba506bea5a7e13d3b85d63c368f10bd19b82abe530cb53c8e4633bd297703bd9deb9fb9eb5015be"
            "cf40903dc2bc003e73f64e3c28867dbe73fd03bef521743d641021be20c47b3d432686be6bcb1cbeb339553e7d6e16bf94b171bde99131be"
            "e9c9dc3c8e920fbe43ce1d3ea872a43d8afeea3d7fb093bac3b875be496fb43c3364993e15c236be9297eb3d8581e83d07e72f3ec913d33d"
            "9ea068bca478f3bd81089bbe4fa0843dc33491bce29d693dde4433be00427dbea66746bdf72eaebc975ccbbd501e57bdd05bf83dbf1f3abe"
            "f6eb21bee07b29be1785483d59e8f73b07a3183d0a1c423df6c53c3e8d21bc3b6ec627be2407e8bef86f9dbca949bdbd05a689beddd6243e"
            "19a5c9bd84da35bedb68c33ca012093d63745a3db3f7013da021fa3d773d8f3d0cc938bdcac59fbd7441673c9f738abda0895ebdf2d2aebe"
            "41bd8a3c9dbb9abe0e17763e0aeea83d9e0fd33d9d77703e61ed09bdeaf7b7bef52f5ebebb8507bedab51ebec9c4acbe3b17963ef7d9643e"
            "bad37cbdd6e900bd42ad993c031991be3ac2853de18ad6bd924d953eb3be0f3d3fe222baab3a263eb5b684be6e336abe7546c1bc22d498be"
            "dc0805be9f6264bea333a9bcd35c42be7c1949bbc5991b3d0204ff3c9b66023e51d657be716656be041e4d3e8ba13dbff87c82beea245e3e"
            "1a02053e29d88e3d1dd366be7b1202bea616bdbe8d798bbe35a42c3d8e1136beaf300b3e4211053eb5603e3e502521be80589abd2bd207bf"
            "4b77c4bdb6cfc53d9226debe81785dbe2d20013e42ab393ed04f14be5bb219be64afd43ca678a33cf4b2debcdc7687be6a2f9abd3c44b73c"
            "10a13d3d9cc2b9beabaebb3d4dfb5cbded518bbd409c0b3e2e23873d85b1b43d8e12c53df6f5803dd4bc603d9f4383bdcfe885be304cb7bd"
            "6a40b33d8a97fb3ca7ce593ee880cabd9811cc3d4c40adbd08c5873cbff68ebd46e45ebeae0011bc8a6e39be3df6853d739304be7aa85cbe"
            "c1752a3c9e5cab3c77bd18bed438463d88ac26bd400195bdc9825dbe7157123e8c5e15bef8d708bec7f9eabca1dbdf3df22066bd2a8891bc"
            "5a4c833deafe78bd365da1be63409f3d10c2e0bc49ac89be50369dbe742759bdf62fe6bdec77023ea79b2cbcf7ab2e3d539859bc760900be"
            "e66045be400802be7fe986be69968ebe74abd7bd299f0bbe758d2cbeb01b80beafd2d9b9cbd8ebbe9d3775beb5aee6bdaea1dbbe4f9a6abe"
            "1a695bbcd2add5bc76feaabb502042be8409b4bdaeb072be280fd0be880288be28a20d3eb8ef1abe4cc09e3c8867c53d215753bda98341be"
            "387acbbc097c23be1adeedbe179006be714e033c2dd12a3edae6013eeb12263ddfada23d44d3593e500bcfbee1f9a6bb7652e43bcf1d29be"
            "eb9109bf187e2a3ecc374abe0dd09abdabc4fdbb42f1b5bd3299f6bdcb2febbd7ac2103efde814bc7666363d4f93df3daad4703ee2c87abd"
            "38b3d5bd578a06be79d7a1be8caea7beb9b382bee30f54bdb506213dd20584be91dff6bd096366beba956cbe532609bdef050c3e9a31083e"
            "9c731dbdb6ee75be71e4ae3dfa2394bec6a701be209a1ebe108288beca5400bdd050913d6d42373e06113cbddcad07bea6bd8e3d22b4aabe"
            "e1bf003e1766a1bd272c753d4f0ad63d89089e3d6c753c3d4bab17bd29a134beee7b533d92afa83d3fb769be0b1827be0a42403eb8f7e03d"
            "602908be5f71c63ce82fc3ba2cf87cbdf8be2c3dbaa7d63bff8800bbc8bfd83d763a65be525f4d3e600008bef04be8bb5f8720be4f130cbe"
            "5d88c8be3e7eb6bd8a8a3abe7bb73c3d2f8189bdaa61423d80908abc91605d3c38d307bd302fb6bb94cccc3d0d815ebdb77e8ebda1bb7fbe"
            "1a082cbeb2d5453e1e479d3dc3751fbd1029a93d7585133c20c886bd07859dbef39a283de85f42bdd097553dd46a603e247d75bdb47ad73d"
            "af33c03d0952abbb1a42523ef8c6013e6a57b9bd6ae664bedd7bf73dd7b5293eab8022bdc73995bd363c593eb403b13ca7ee393e4631a6be"
            "347b4b3def539abe2b602fbe3049ba3c8f68e4bb3cda933dced3a4bd84ab0fbe82d9c1bd7590fe3be4940a3d8f38343ba3df3d3c5aa1bd3d"
            "10928cbcdf0a97be5a563c3e9bd44bbc2eaf26bec292803df530173e7d95643e948f3a3e54cca7bdbe49ef3d3006dabd860e97be0b14b03b"
            "e19641bee90b06be117d813d6b943fbe6c0240be2c7a15beaf73de3bbc8dc43e63090ebe232458be9b9d213db06f59baf06012be05be6fbd"
            "d069febae6703b3e8ce5f2be0185a1bd9311d4bd55ab11be9214493e749674befac73c3df8bd323e76568ebec4a91ebd06dd1bbd4d063abe"
            "a3fb4a3d4c67abbcb7ee7abe5cd4c7be448b2abea6c2be3c65155ebda907aabef380d63dee98593e4c3b96bd4dd5633cae12993d8a06073d"
            "fc66f7be97b8853dbaf5acb9752dbabeae1522bead3f073e74e4093e03422dbc9e4025bd3b1725bd40f42fbdd5f03ebc0206c3be3645a1bd"
            "40b58e3b4b2869be93cc1fbcbedd8a3c0dcb6f3d2a9653bee5c35abe6a8044be6c1399bd96a94bbe39d27a3d1f3304bef3fb843e87b8a2be"
            "0ffd7c3dfd2e02bc2929debd8f48673dc9cf683d0da995bd078c7e3cac442b3e402e6b3bf12569be2af83abd6b68a23d24759e3d3eb4193e"
            "2482aa3d5067a8bdf6e70a3e88e80fbde1ba853d3dc667bec7ae853d90e9923e45420e3e68d46e3e0da6ac3c25ef813e87de0a3dc8be9fbb"
            "06ded7bdbf45143d9a7ff03ca2f03e3ebec21c3d67c64a3e292b9d3dfc2b3dbe1744203d4093d2bc8de803bec779a7bd90c605be6c0b1dbb"
            "d06d04be7302f5bcfed085bd697a1d3e8390853ee9befdbc7e163d3e957e12be1296323d62d1533e471cd33d69f6c93c16b00ebec95f04bc"
            "2be6353dc6ab933c7607e6bdd11c5fbe73df9a3d31d40d3d0d4cbabd8bb956bc6155da3db947863bc99749bd3d2c47be75878fbe033d9bbd"
            "31267a3d9d13083d9bd637be0bfa52bd19610e3dab23fc3da774073dba4517bee6170fbf7ee097bde9a38b3dc6eae2bbdf1af83c26ffedbd"
            "ef8d223e4c5574bcdd7662bef7a215be6e82cf3d4321b23ccac5ac3d99b1833cb1ffaebcf12eb0bb8b55ec3dbfd7f7bc74e3f9bbdcf8cbbb"
            "06ad20bf1ef34c3cbc2367bd1ff05dbea3374abefd3987bd6a770c3d10432c3e4fff15bcec61373d38e562bda1b186be3bce3dbf4cbda93d"
            "d63e163e45dd02bdbd6ce43bbd4bce3d17b7cf3d7805343ef29e993ec490bcbd9acb12be7506c63bd11ef63d672b2fbeb1b106be162be53d"
            "f61297bc7998063c5122a73d9a2c193c3be60bbd3d3d843dd52c9cbe0954293e5784eabd48dcdbbd332f1fbf1f20aebc418b0ebe0bf69d3e"
            "ed33b3bd1bfc82bdcad9febefda1833d364291be3652d1be080d793d8825b7bddaa7cdbd8f6872be1a1e1abe8725bfbe99a3e83ce12532be"
            "25f5d93dd235263e62435fbdd24e09be40f3a23ddbb5a2bc949a76bee9c505be2326f3bec19ef13d46a81ebe6b2a9e3d5ecaf7bda0dbecbd"
            "e1f027be2dc74ebcfe808bbd8e9b133ea2fede3dbbd57dbe5d1210bf19b1143e8388f93d1e47cdbd3947033e53752b3ec91b23beeee09bbe"
            "1ee4a13d755c98be9b5db53d94553b3c6cebb73d8f49e93c3b8d65be6877d2bec002af3d0addfb3db7cdf7bef12ab33eba7d863d04edaa3d"
            "7b5f263c9012b8be8b176dbe698c253d9fc2ddbd0ba58bbdafafec3d868235be6225b83c88781dbec6f1953cfba69cbe292cf7bde516a0be"
            "92e0073e543ebb3dc0cf78bedea895be31c069bd0ff279bde2e4cf3c2d43d9bd862e083eed67c7bcc024f33d4121193e0a14b13d669cd7be"
            "f29c0f3e5507c8bde85a2e3e219fc03db3d14cbe0f38803e91fcc83c98aa683dd400713d674b40bec74a6d3e78096fbcd049903d18d8cc3d"
            "cb4dd63dc876083d903d65be0f02083da1e77dbed12edabdea47f7be29bb92be20e1a1bd30c4233de79408be0046b63c9aef9bbd37f1c2bd"
            "48453abd2f8a25bda607f93c7ccf36be381f8dbd0abb78be5ac0e33d1289edbd9e0d043e874f54bea843383c61422a3e1ad8f0bd86130fbe"
            "ae4486be058f1ebeac7d4dbd303ce43de9975d3dbfc62ebec2b0a73ce131443e80c173bdf169a63d270e4b3e85ad79bd1ce7133e28d9093e"
            "14b42d3ee4eafe3cd2c0a4bec5262b3ee2f98c3a75fdddbd962341bd0027a83dc398ce3ce547c039d0d6c83d3cf8983e5ca854be1040e6be"
            "4fcdc1bd3ab24abe7d4ceabd8702463d7f28a0bd6ab298be7f3cd83c58270ebe73027e3dc738623d6f07dabdec30423aafe3da3bc040e3bc"
            "4a9a3b3e28cbf23d8a6a0cbe936534beff76643d8f221dbe397088bd6a64c9bd50aea4bdc8baa0bee5ff293d69a967be7b86b13c120e2a3d"
            "8dfe8dbd863c973e9a9e693deef2b33d3ed980bd1cff0c3e6f04edbd6f57acbde3da91be85b293bc9005df3db67685bd1e691d3a19d262bc"
            "0c7fd1bd47833a3c61c4cabe86216fbe28b003bf7a421cbe2168b0bd9089883d322d013d8949d33d0c2d8fbeb0ec6bbd7d10b13c7151023b"
            "23a40abe52f383bde3fd2dbee1d062bd9217cdbc00f001be0a79cabedf938fbe91d490bd76edc5bb7d1d10be2178593da81e0a3df770023e"
            "9cca4dbef510513e9a0b59bdfcc26bbc5e3c5cbe0f999f3d81da7fbdb82dd7bd939f7ebb0fe08c3d0cdd02befd3f24be92e030be67c36dbe"
            "e8426d3d4df463bd2564b33dc2a5133eb7bb34bd717fc7bd579f82bd11b6e7bcf89505be5b7ea33e6682c83c3cf72d3e1c1e8f3d1efd0d3e"
            "925c273e54642a3ee8932fbda93c88be9475cabd97f3643dad0c5b3e33a5c2bb03d5793d6bcad5bdfb16193ec01091bef62362be6b1571be"
            "74195ebe438ba33c66621f3c502a7ebdac7bda3d1b3584bd12b522bdc0ed31be3f7186bd0891273e0fc1463ec21c4a3d79709d3e7b46c23c"
            "7672febbb5854e3eba1e85beca1fdebdc0a212be7da175bb1966503de74e18bd864bcdbe1e7a9e3d7ea09c3ef76e93bee44dafbe60ba7b3d"
            "f7ffec3b23da673d045a69bcacd7643cd5f21fbe2a7f92be012b2cbeb7b505be568440bec44786bdf6b001bea596f8bdf392943e512879bc"
            "7766343d531157be25c2a8bdc6a3b33e7609243eab051f3db4b8d93de2c73b3bfce54a3e1aacb2bcd06bca3cbe132ebecfe7b63d52d5f23d"
            "ca411e3ee9a5a3bd0a14003eb43bc43cc246f03d0cf0703d5615f8bd505f45bb724d88bdf58d543e4b2326bca6478a3d0267613d73a8043e"
            "9b139e3eb44009be2b7eda3c856c2bbef619f8bb2612dabd1252853eb9018d3e21daf93c650b823eaa9f16beacb328bc121dc6bd47e20dbd"
            "6513a13d105a5a3e5721883da4a7b93d2ecc6e3eb9eca1bd1c34963d6a6c80bd2b41d23da647f83d06e4643d9f1d3f3d75ed613c97f14ebe"
            "9c9f54be9343513d9d0f32be9452f9bd82dad33d7a87133e44235e3ea59e043ede654d3d6e1bcfbdce26c83cdb9b8c3e03d4b8bea19f9dbc"
            "e664153d5370f53dbcf15bbe830741be9a5efa3c224fb0bcd4d523bd158aaa3dd384babe411b373efc68a23d2a1066bedf701d3ef5d65b3e"
            "b84f88be8c62e83dd0d3da3e8ecd13bef484c1bd337ea5bd893c8d3e8408b63df9777d3e861c42bef227eebe7bccf6be0e1bd4bd86aebabc"
            "730a23be0cf79bbde72219be8d62d8bd38cd28bd7abdfc3c850b80bd65de48bef82b443d5fd31ebdaf36173ecbdc28bdc5539cbec7960d3e"
            "e88b6fbee1bd6f3e5c70263d93d5f8bce5a804bee94576beb99898bd39e31e3e3fbceabded1a17bec33f26beefd5653d8e9ff0bd9c094cbe"
            "14762f3ba34075bea395eebdbf9816beff010f3d34e9e9beacb1cfbdc4ff083dc1a9a2bd9b6614bea2242cbe6aafeabdc24094bde18785be"
            "4f8a9bbe14ec5dba2fb73ebee13ae63dc8a6e03ded538b3d197cdb3d5a2ae2be8c6f2ebe2399f23d6a538abea20984bd580791be9f3e56be"
            "50ab533d5091afbe639af1be251c373ee493523bdf7574bd6c049ebc36b1d23e41da7ebc8501c6bebdbd2d3db9d1743c0b8185bc0966aebd"
            "3371a13d8c1fa03e0205613d5a1df4bde756f5bd01c2a0be1fb9813db3e36ebee4e97bbef26ababd6bba84bd472a9c3ee7eec53daa44a5bd"
            "5faf38be1c2231bef321cdbd4b23ff3d38480f3e0d060e3e08a52e3d8b8d23be428162bed56399bd3a62c6bccd29a8bda238a43df237bc3d"
            "33f97ebe3234e8bdee10213a134f46be97eb5fbea2ab69bead6d933ea3cd29be99133f3c44f42bbde4e2b9bec2b539be4acb45befd8a7fbd"
            "d600f83c3295cd3b5685a63e4d0391be4a24903e268727be654e10bed0ed71beaf8cfbbb7890c93a28d36cbbf44e8a3a9dd6fe3d73dc83be"
            "ba909bbd06a8e63db557c8bef9cea23c0ef014be53b2fcbd9875c83da6de45be99b2e5bc861f06bd90126fbe8f703f3ede998a3d348b353e"
            "ff69aebe34817f3d55f143bdc17bdf3dd7f77e3db44a5dbee1fe89bcba26cabde2d57f3dd294273d6dcf4cbdb58f9dbdbe0df4bd37c835be"
            "010787bd1f511b3e224000be0fab63bdafe27c3e526acfbd80dd14be3289303cafd32b3ee5694b3e662b223dd718e0bcd3040f3ea32a95bd"
            "951a8abe5422dd3c040242beda2f56bdb3a2603d9c9d233ddd8b263e0c27e53de6862ebe53619fbe07f98abe40e4d23cadd207bf1ec8b0bb"
            "25c04e3e8071ddbc8c0094be293687bc62b803bfeb8af4bd1afbed3ddb6b813de5363cbef010623df2a95c3e06380c3c3b607c3d4beb42bc"
            "9a8df0bdcfe902bc3e8cde3d994db13cc5719cbe1cbb0dbe35bbaebe1dd2cabdb3a64e3e9010b23d7545e7bd07fc91bdde2d203df5bab53c"
            "abe71c3e5fec8d3dcaaee93dcc5d15bedb43cebc5c026a3a83ae61be4af106be6b90bbbd0f695b3d2cf7283e965212bfc25485bde3a82a3d"
            "60f46a3d085000bd6f551b3ed9cb35beefb3e8bcd02ac43d2890153ed3362bbe124d35be9cfc02beb15b4bbee279cabdf8fb7abde3a3b0bd"
            "6ce6f13cbc4a673d52dbc1be014cbcbc79a1dabb35b3aa3df6f74abcab2ca53d5ad3713cbd9214bd367aa8bebb3610beef3f05bed935e4bd"
            "d674f93bb9130abee4ef5abedefc393e5a55643e3f66013ea9c996bc77386ebd158cfbbc93fc3cbe78792abe54db093e7f3f00be15851abd"
            "1b87a7be28ac693e689a183e7e5051bef906ea3d1e8224be85129cbde4981b3cde8af2bb2ca5b83c760328be9e9fa0bd08ba94be702d553d"
            "00bf1c3ed1ca693eb69a3dbd80fb0a3e84c68c3c316317be50fed2bcfed1893dc641ab3ab9ddc9be1ed6cebbe3b4d03d01e4ef3d1c24063c"
            "6c27c83c184e9dbdfe07d73b0caec5bd46c7d43e1c80803d59672cbd5d9b8d3c8154d03d4da0f4bb161eb5be5c1b5dbe6bce18bfa148b13e"
            "f65c873e3786a13ba533a93ea1d7e83c6d7ed4bef24ec03dbf097cbe89c395bebb17643de96078be99114abeb23f173d9c60543d0ddc893d"
            "c520f6bde9aece3d9da7ec3d8d8bb03d2613943c209fec38d6ac24be9f52c0bc9eb722be141af43c8d6b90bcc4e21fbe6df8943b94f10dbe"
            "44e8063e3df1453ddbbfccbcfbb8943eac76d63d7aca6dbc05c077bde9aa8dbd47dcb3be3315f2bce17434be0823c73d117cccbda9d6afbe"
            "d86c03bd1baf6dbd74b641bd68481a3dd1da903c7c85063e33982ebe818d29bd8cd92abe3924b33c04ec433de33deabdfd48d73d784e853d"
            "6a787dbebedc8a3dd8c3adbcde5758bdb70cd4bd4d79f93d0ae88fbd6a6f98bde2a0a0bdcdbc87bed57031be0a956dbed5c120bd2166943c"
            "a1d0853dee2f0abd13fe213e9e10debd125259bd2e100e3e739c9cbedbae49be467dea3c36cce6bb5eec77bd7a54c5bde402fe3b5e31283c"
            "93f2273dd44df83dcbf2e2bcecd53c3d3b36a1be2027fe3d957208bf7f06213d17809abc1a76f23d553f3cbe974e0abe1c4b7c3ce65babbc"
            "aedb8c3d26183b3dd1089dbd9fcac93d3e1d74be2d10b6bd937eb6bd289368bd4ec322bca3432d3da05ce7bdb841c5bc68cc88be3868983d"
            "8a7d903ee2f6de3d46462ebfc76335be8378183e533240be7520293d550212bdc0b8f4bcba1e933d6cdb87bc51bd14bec4590cbe75b3893c"
            "e98e2d3eb25651bdc90f373e949109befce93f3eefeafcbbce0c68be1cad573c490b97bdf1b6153cd3eaf53d5c6319be059c80bd288d54bc"
            "11c27fbec71524be635f243e0ed853be78c15cbc26f9a7bc8f812bbdbfdd363d3122763dc0d72b3e414305bdee138abe0a5464be21d39b3d"
            "b9e5d2bde1af253dd3f5fb3ca09e4c3ee7b1963d361c003ef2618c3d970e233e71e6f43c505b033e9df1febdd2950e3ee1e208bdf39756be"
            "66a2f7bd456d343e606b22bee8aefcbc7188f2bccc0394bd70fbca3d6f852abe23267f3dcb45213e6db2f03df5af16bd2fea4dbd9e18e3bd"
            "fd6b93bb0933473d6146033d21b7cfbdee86803d1ec403bb7cb1403da462b1bcbc77883d167b75be54269e3cd9cfa63df0978d3ec2db823e"
            "4d4680bda8d19e3d99bf92bef1a1d03b0e21333c208a5b3e64f38e3d8f52813dfaada63deb3dffbb496f11befe9197bd201f86bd389edcbd"
            "71ff8bbc18a54abec3a611bef8054ebe5d79b43d1fe51e3d85f64b3e08dd3c3e5b930c3d390f7abd02bacc3c749c88ba5e4e6e3cdf493f3e"
            "cb6ea5bcebca4e3d40067ebdb5db76be08a0a8bd9758ae3da78fc0bdd86ed33da2af11be1b7ed43d3e5d0abdf334eb3dc8c739bdfcc386bb"
            "1edac73d84e0703e095432bc9a50a4bc72a23fbec048a3bd07128cbe5b0f9cbdbae7183d56a1aa3d5abe05be100250be8f75693d0999f9bd"
            "3b3086be8bdfa1be51491bbe8041da3d427765be79c2edbd8ac30bbebd9061bd7652f73cd7a52ebd3bcc7fbe6f01103e575e573d1be7843d"
            "faa4bfbcf3b66f3d784080bea78e07beee18a5bda5f88fbefc2899bea2d482bd06303bbd10aa083e59747e3ebfc57abd88ab4abe9c2d4bbe"
            "573ffdbd5f475cbd7f66a5be4d5b39be71aef2bca46e403e6f9fb03c2ae0b43d96359a3ddca886bda4bd3bbe03d3453edb976c3d806008be"
            "d32ac3bdd8a4f0bd34183cbde4abb83de60b0b3da3d481be647646becadaf5bcbeaae53ca60975bd5f58273e476166bcad654cbd55da3fbd"
            "5487b2bdaec9aa3d1cc78cbd4c0a94be2c9c1b3e92ec19bdad2d573d4a6a9d3de7c0883efa25dcbe9122fbbd021220bd3254c8bebbe2fe3d"
            "7e4c8bbc5a196c3ede94423e092de7bdd88ba7bef003153e4695413e6d32fc3da035ebbcbe50a93eafdd17bd14df80bd39a69ebe65893d3e"
            "aadba6be6177753c0af7c23b514086bbe89fedbd7a8e6fbe8a3e09bd5d1773be103daabc4b4937be37226a3e3aa61c3d8066af3d9270313e"
            "f140f03c24e4183eadddddbd5a78b2bd23508bbeb4aada3df829af3daa3a52be70ed253da026d3bd0de911bea513cf3d0eecfa3d742b96bb"
            "c73f01be6e36c0bd1e968a3d7827e6bd015c02bc2634d8bc8a3c8bbdfb60d5bd5cd288be3df8c93ec395efbd50c0a3bdb67f55bb7548acb9"
            "139ea93db7ded0bd9b7ec8bd446b0c3e59b8afbe7b7932be26e1ed3d2f53c1bc860a673ee7b2f2bc2c1071bec7d6523e8dacfc3d22d981be"
            "2250a2bd886428befc01f8bdb5f1e2bd512703bece2434be300860bd4286903d5e469fbbac7078bb40a299be3cf3033eb6f6f5bd3c9b033e"
            "da4f32be2d960bbf2f54823d814ed0bdca9a14be22b016bed2aca8bdc3e9dd3df8b4f23de74a6c3d3dba8fbc82d820be38f5a7be8f5d0c3e"
            "4e04f4be5affae3d349a403c77021abed9a08cbe3e1f7dbbf871c43c9750523ee6d58ebda6d081bd9085813d7677a5bd1ae7fcbc3166ccbc"
            "0a371a3eef69323e8a9b37be64ed8ebcdadd553e5f8101beb439693d7d935f3e5a548b3dcbc24d3e2cf08cbc7b43533e3bd21d3ec113bfbd"
            "ae8a9fbea403ed3dd4484abd52a271beced9d0bef54009bea051573ea2ce0dbf8bb821bef834b7befa589abe34b977bd8a5a823d527c573e"
            "7b8a893e209b173e4a89b4be4a9b333d42913abeb68d0cbe7883ae3e4bd9803eed0d01bf2dcb523e13e1ed3d673ad73cd80ce3be4838573b"
            "276b503e19875ebe77509c3d88881bbd144c47bde9fba0bd828b84bd504643be6b3222be14c591beb6dea93dada6e63df8717b3dbe48303c"
            "f7af3f3d885110be875081bd5abc373e6f258cbe4549343e1199b0be9c1578bec29d5bbe0f2007bfe330643eb707acbe35d0103e847d1b3e"
            "b181aebb10aed6bdc7b2de3d71f0023eb39bd6bcf7d1873ddfadb5bbaadfdebdf105f53e3858cdbe08fad6bada8b76bdbbdf1b3e48b6e63d"
            "0cd8c93da2e369be10fb49be59d515be1aeb34bed51a0dbe477fbdbe1ec9ab3edfa5223ee25c95bcaaffd0bd7c88943df4ee8fbde096d5bd"
            "28258abe28166d3ed4f3dd3d25a76fbeb7de2dbe6e57db3c92f6e7bd349e82bde314683d0dc410bfa8641bbeab9ebbbd274758bc88dae7bd"
            "bf3a793d4afd6ebed0f0aabd9c86ce3d62531f3d829e0b3c1917b43c0227cc3d3e82c03b890a97bd11dc593b0cebc8bb5e9197be527f153d"
            "bbd5a7bd7b7c94bd4848553d94f0f9bdf442d73d6c4b1a3e99a24c3d1236aabd8ea91bbdfec3ae3c0766d8bc2d7c13bed063113ebb63243e"
            "bbaae5bdf971543db238223c434d7cbe1317d8bc2e53a3bece4d2d3e9b7befbc57ad363ddeb3db3d9b0904bebc0210bf3b824fbe34aa9bbd"
            "f77f0fbe7a2907bf0516c53daf9003be2d6837be787214bc02e78ebda3a3e13c53d995be89c989bdbae0b63d337a70bfb0e294be2839a23d"
            "e7a4e0bdba92003b8dcf79bdd3193abda86051be204de9bdc467a8be5c6b96bd592d2c3e59fe18bd460420bd8a4ff7be9a5c1e3e0ffb18bf"
            "89281cbee7c8873d59242ebedebbd6bd64facd3c780e233dc51f03be7021323eeb3d0d3eeee3143efff8f63d97b574beb13a2abe3f18073e"
            "25f4753d162337be6891bdbd5816c93d8298e63d814cfd3dd5253e3e7bba3cbd3656f13d1d0113bd67816dbd6840943df41da4bed8944fbc"
            "9ea58f3cfbea50bc4cc8243ea12e57bcb580f13d9188a43c0088c6bd8d18903d88fe48be6d9de7bddad09abd42715e3e1ee3063d387e2fbe"
            "45619dbd7e4edc3d87af20bee32f993e559e23bec6cbbbbd738b5cbe8a82fbbd2907343cce450cbe01c0e33d5956913ec28c00bdb976c53b"
            "b1f5bbbc27d512bddc8a17bed3b8033de0779fbb1846c5bdc9961fbe52488abeba6428bef7c8d83ca3ebe1bda6eff23d013ccebd9f178abe"
            "59e72cbdf6366bbd64c1b0bd64d26ebd5f4818beebcd5fbe071f96be17c1c8be04c5673d1bfccfbda25e51be6435c23cfb056cbee15739be"
            "ebd84bbcf5d430be42be6cbee2eb863d718839be6d7517beb620b6be505f94becf800f3edcc763be3b3362beeab30b3ca62da9bdf5a39cbd"
            "5d11cdbc8f47d83d8ecfd3be7f4ae1befb90a1bec165593e2d913c3d4f34bf3de43e173d02fddf3da10d90be1e701ebd13b367bee60cbb3c"
            "804f01bf917bb93d0e1e62bebf3cf4bd639ab6bda78d8abeef36dbbd230384baedcfa5be7b68cabd164d45bdd2b55f3dba5fcf3d1748c9be"
            "e4b3333b147a5b3dbc0dcabe52e04fbe1639afbeb8c53fbed2e186bdff99e0bd74d25dbefbc9893d21d0e3bdfa0f7bbd90c7523e67abddbd"
            "568002bd22ceb7be111f273e2f99babde74b6ebd708f5fbc2645cabdc499eabcbba7d5b928a8f23dd9ef4fbdcfe02fbbb31e273e317bb7be"
            "118253bec0e321be565124bd6ec4073de9b0173d07fd1bbe50c0173b6f3385beca27783b8a538f3c24f864be58ed81bedffd513c27c4733c"
            "bc3e4f3b578b353db4758a3b947edebb0a7438bdec24273e74f932bded36473ec4ccf0be5b35c73d2b4bedbe8ac097bceb9e96bd8e4947be"
            "e8cee6be5ee15a3c9b6e5dbe3c17393dc47c7bbed52d07be0a8841be273a26be0680ae3d48f8cc3d0514113d382bc2bdd15c8fbdd6ca36be"
            "151383bd7a40003e1fbe173d4cd183befc10cc3d1a3a243de13607beb53650bd98237bbe541996bc42324e3ddb4db93dde6afabab5e2ab3d"
            "01ffd93d539e77bdc2660a3e74a6db3d74449fbea7f877bee25f89bd8e62063ef3828ebcc314d2bd44a4353d435f8c3df2fc883e06d12dbb"
            "5ada7d3d8a4ca0be7ce3febc5bccfcbde4efdb3d062416bc903fa7bddabd6ebd116096bda82a133ced33f3bd7229023e98bdf73ce8b82b3e"
            "2d403e3d465742be3d691b3ec6fbd13d86b69ebcaa02dabd3eb5cf3dbe160a3ebcf3a43dda2963bd27912fbbd4c4c2bac76355be68ff193e"
            "d433a3bde985cbbc03ae14bed965a7bd02c30cbd332e973ce1a3013c1659b43e950b01bd877f72bd88507c3e46f8bbbb0b9eb8bd942ce23b"
            "a1e7923d3790393ef8f4b2bebd0cb8bd35aac23c46410fbe4111353dce3a2dbe456f94baf197483e16aa93bef008273ece4faf3d759339bd"
            "100e033ec018333c56a6a8be5ca820be3ac3103e11a7483ea462b43dc6be5bbe8d44783dec8662bdf47b183ed3e0623d7f5dadbd1e1bca3d"
            "f0a0e0be06598dbdd57052be099493bef665f1bde5072e3d6e6d9b3dd4d42dbde25f713d096076bdc428f6bd0cda383e484338be00d7193e"
            "6bd57ebea43f84be3743513e4ddcca3d1a2efbbcc54e52bee74993be4b7bd7bdeed0283c7ab22fbe3c389fbb04cababc84693d3ecb0dbebe"
            "99fb043eefe7323d5dc8d2bc7140cb3d9f870bbb98d8063de412073c0910673d61a7983c7e7793be1747f83c221e26bdc9b1a0bd98dd713e"
            "e49b813d8cb253bdd7194f3ef611e83c8b2e5c3ed9497cbdf6bdb8bec2c9c73d67c5493eae28373e20d09c3d793ead3da13821bddf07973d"
            "13eba63ddc19653ce40024bc5724993d678cc6bb157c773e36fafe3d1150cabd677eab3d670126be317471bd1da7e43d4eae22bc76eb1f3e"
            "cbffc4bdeeba0bbe3de5b23cbc196b3da9e7363edcd4993ce28a1cbe2afb3fbe3dee093dd89c153e37e5b53d1d9db23d7e5a1e3ebce7d0bd"
            "2e7a153b6492df3d68002abded28afbd1526b3bca5d994bdbb43423ddb29acbcb384053e713601be1a3df2bdef8547be316b51be0ce91b3d"
            "cc1e493daf07b93d7c74bdbe4092713de000c4bd53e36c3eba562a3dee820a3de9aa4fbe7cd5e4bb8318853e29fbd63cd81c433e1e4867bd"
            "e8582a3dafd2efbc69e81ebe4c53b5bd637e61bd4342febdc32f693db53e5a3da4210ebe2a2fd63adbd24a3c7ad106befe58b9bdbd0b333e"
            "8c2031bfa4aa8dbe75af9b3debe115bebffb58bed5a27cbd6031043c53bff13d866c0a3d8b70863d56d0783b9f3cc6befe52e4be9086d33d"
            "f64d3b3de9822abd6a45bb3de785f03deb8f473edc49e23d6ed5863d75efe73cad1851bde1e1b93b60b8a03c9fc349be9d021bbeba1fb4bd"
            "dd6850bdb70de13d6354453e5f61ab3d1698e53c03629abecbd965bee50f983dc37697bd32adc43ce3e7e9be416c763d0f83db3cf2fc8a3e"
            "173c5dbedeab573eedb909bf12953e3e6ce543be6b6971be3d06923d350554bdf25a16bee07583be7305ce3b4302adbee35c603d8bb093bd"
            "e89d053ef676ed3d31044abe8e73d9bc85fa2e3db672053dfe4bb3bdace52f3d2226ddbeab1dacbee68973be81beb9bde2b819be44374abe"
            "8c46c7bdfb40603d3f816bbd3f2307bd1f6b593eabdc05bdd48cafbe5451503e0c201b3eaea5c4bcdc7a813d7310a53e2c11e2bde13ab7bd"
            "847dc6bdda5c34be6635093e9c2836bc13b8383ea2ceff3db34642be24ba33be5dbee43cd0c7ca3db26227be4ba5983ee545a7bde2386e3d"
            "092f283c1366b83b398295beccc68bbd61e7bbbdf9f1d8bd9a316c3e5b2ef4bde79e0a3e1ff95ebe3e8b3f3e4dcd00beeef535bd681d2dbe"
            "120bd43dc55d373e7351a7be87ad30be6dc7c33d9cb64abe241c9dbc22d85bbe40807d3cdc9c5e3be83d5c3e013f5a3d8df3383ec8d3dfbc"
            "17e4f1bd4f8a8bbcd65e48bd7f9d333e3fe761be722af83d23bca33cc7fc9d3d78598c3dba2f50beb3612d3d101f153eca411bbcfd5c8ebd"
            "fba30ebec73819bd44d0babe5a9af63c95775abd906126be86474dbea66244beeb8964bed8432dbe0721a53c39f20fbe821f84bc1b4721be"
            "cffa393e4b5797bd5fd50c3d149ed33ca775cb3c915f943c36342c3db16879be22a5f33dd3b203bff0f5333bda52033eb3bc09be2f24723c"
            "41f358becc127fbe1656113d59f2e2bdfac2a6bd5c7532be27688dbc9d44f03daa5b713dd403f43c4a66dd3d49a657bcd82492bd4c0a3d3d"
            "26e3383e4311d73d41a749be9b26403e613b7cbd0fa810beb431e8bb3711ae3dd01c813dc22b62be88ec7abdf9a32f3eb6b85dbea8c8e6be"
            "0b2ac03d2bb2db3c742127beafc665bdec8505be251829bed004aa3c503593be8488833db70b0f3e8527d53db08d83bcaaf7f3bcb9e0e43b"
            "013b85bd3231c63dea9779be25302ebe10d85e3e9e8f5ebd7315f63d1fc9a63d11e1aebddf3a80beb443a1bc3f7e82be136f02be3df989bd"
            "e3b934bed22da23e2df2c23d5a539c3ba430cabcc28f313e5a1413be0c560d3cd21365bed3a7223e1c3c833ccdc299bc5cb20a3e871e253d"
            "dca56b3d6a31793b6148f7bd447d7bbdb0539dbef9e6ebbdf0c6c0bdead6a83d38142b3d763a803d157008bc9f5662bd71913abda613a8bd"
            "5aa851bd6431bb3dc1d109beb1bdd33c741a053d12cb043de96fa3bef4a0aabe416c0dbe4b280b3d44678cbe7c1880bdcfc8013e06942d3d"
            "25e391bc2bd6f03d6951943dfbd336bd3bbcec3df7860bbd457f9e3d6bf0cebd13c8463ee0b9c83ce681cd3d33d2b5bd734335befba61fbe"
            "14799e3dc36c2fbe98d72a3eaa2f8b3d7e88ae3d159264bcafdaadbcebabd63cb684c7bd0b6406bd2973a03db166e5bc1ecf31bdde48083e"
            "6586153e1f05c63e6ba385be5a22d6be3e214ebe6e4048bdaeca233d797e1e3c2e6b973c698a04bd0e0c8dbd535c15be9dff02be0335cfbd"
            "9d82a2be1b56f6bdbc5dd8bdf0c33dbee78f97bd210190bdd0e54fbe0dedb7beba5d08bc40e1383c2148d73d2a816abe338d0c3eace18b3e"
            "6412003b0d2a603d53f23ebe65c890be1b743dbeff68083ec8374dbde3af1ebd4577d5bef4b7e83d1586383ece212ebde0373fbea08f093e"
            "b80c82bc721a3ebd64f50dbe42c25b3dce73203e78393abeef948fbe3fa0283c274ca0bdcdf160be15037abc236c223d3f8e833ec2a94b3c"
            "56202fba7daa2bbe569b17beff9b233e4877533e1cd920be87f90c3eccf0bd3d4b87fa3decd3b3be6868ea3e070469becd5631bc408b5c3d"
            "d500a03d8a2414be1e4e513cf97b24bdf34d663dd04b3abe4e7443be0b5087bb151288be6e708e3d0760b3bc719fd53dcdfb333eae201d3d"
            "98509cbd7f41993d647ff53d57528abe4f1bc83d0da913beed6b403eb7114e3d4da4b43daf331b3de830fb3d5b82ea3d300385be6df5943d"
            "4c11513da28bac3d8818a5bd9b7921bd1220dc3d0dc517bee964163c8d78863df447543b1079933d522c893bbadea83c62c6f23aa1817abd"
            "55ffa63d67ebbb3d15d5a23d839714bead18ab3dc5ce36bd5101923e0209c9bc4422923b60a2c1bdcea302bdfef6873e26c9afbe2323aabd"
            "79f9863eb404693e2ea42abdaa88a4be531c97bebec1c8bbf4ca0e3e8523ad3da580dfbea1b47d3ebd14143ea24746bdf0148a3ef8b9a13d"
            "9e48bfbd1400b4bd62ff843d52690cbeee0362bcd63e8e3da77a6c3dcc0dac3d40695b3e247b8fbc494297beb210babe058eb0be9553c4bd"
            "d05d35be0288c63d2cbf1f3e8a3dbc3d4d1a36bd39d5233ee31164be9f6f61befc8f5cbe8ce6a23ef72ec6bd41af063ed4b8acbeac4fd4bd"
            "104a25beb9e2c2bda9eba33e867adebdaf14d3bd0932023e6737b33c26fb90bd1a0b41beafa473be8c86c6bdc5991b3ed7c4023d46b6f1bd"
            "776d4cbe3fee07be610e373d396e7c3cdb9db2bd367410bc5ac6dcbd1bb5163dbb7ca4bd5b6f2d3dcf1c48bed9ef053d3d1294befe8570be"
            "1953aabe7c1a2d3ecedb66be8e59143e152c0a3e151ae63d7b882c3d9697bdbe4c0a83bdc79f08bce8efa7bedb22a43dc5de81bebddc06be"
            "6091013c5dcbe3be00a8ecbefa8e013ed2822b3dce21013ef25b5d3d9259e13ea46702bb4c4a613dc0902abddbddd9bca5910ebceb720abe"
            "68cba9bd724d253e102bedbdba4a51bee7cc32bed4a723be93f628bd191950bec49734bdeb97dabdc20112bb019b933da2420fbd69017abd"
            "51b437bde08ea9bb79170fbe86ca0d3cbf02e0bdaee38e3ecfb5cbbc00397dbbe5f503be8e2f0bbe3b5c2c3d830ee3bc0f8359bd5069d2bd"
            "af0ab2bdbca1913cca79b4bceca803bd925275beb9f80fbe241a463ec6b68e3d7a668b3dcb00813d80a7e53d54e91ebecbe6ac3d3d18743c"
            "68672a3ed0769ebdc5f8ae3ef47f88bee852933b743b053e957338bd6255e5bd1f8c123eed58153d555fe2bd743e413ee340223ebbb1adbd"
            "5d1b54bcaaa0823df30d9bbda981a43ce6eb56bd0346e0bdbd728c3de2d624be88d8573d986137bebafd90be059a5a3e99b77d3c599ee13d"
            "1f5ae13dd123aebd5e61b73db0d0b6bd75dcab3ecb185dbebe914a3d2c9035bdc592713e828b3dbdb973edbc6a5ac43c6ed0c03909b82cbe"
            "f1f8ac3defd45a3e074281be6cd901bee603ab3e6ebf23bd75eb09bea4a2b53d69d5043d4d74c8bd429a883c962edd3d70ece0bde8d15abd"
            "eb083bbee51ecebd7d9145be22f8d0bd16fa1cbe4efd83bdf31dad3d4656c0bdd3c187bee4488bbdd0b5b6bd390925beb579ccbe0899cebd"
            "e4b0e53d29c822bec20410be8181e43da05c25bef1a968bea62a54bd2b55f0bc64f5923d181c14bedfd4a23c94151a3e34ea023e38e7983c"
            "d23987befa090e3d6aa693bdad39b2bdf0bbfebddecd4abe1b16c7be2215c73d844a1a3e0e098a3e8e483cbe4661bcbbe954cbbcf1a7af3c"
            "dfb1123d00e3d53c8359a43af1e95cbe8353233e420f0cbef741013b5282c5be3d306cbef4f0203d9c3c2a3e30e34abec9a300bee9e0aaba"
            "4a78a13babce1ebe15d9003e45876ebdfeb700be76ad4ebb2dafcc3d61e7e1bd2f7e72befe98bbbd9ab3e1bc8531debc4bc78bbd70dcd3bd"
            "b74e823c630da03d94eff8be58baccbcdcb7efbdd1efba3d4ed0e8bdd82cb13c2c1ac83dd469ffbc971b96be87e0c6bc06c07dbd5b3deebd"
            "e44142bdaf94053dbcd200beda104b3eedaa733d38d9bcbd7c5042bd348d84be90a5a33d6d70d2bd332fdcbd0f80a83c3bf8cabd1223343d"
            "3d0de9bd2755b83c2970e23d0a7569bd933d6e3e7e3193bd3115bbbdf5e1773d21b2923cbf6cb83db3f641bd1d13c6bcc280f9bd0cb7bb3c"
            "6e4d053d06fe9c3d327f30bec5820d3ef1ec503e0d5c9ebef7e694bde9c6553d889147bc93b489be849136bd4176753efa082e3d63d1863c"
            "b4a8c73dc5035abdd405f0bc02c303be60334d3edd87553dd00e8e3da2934b3d599d193d4bcfe9bc492cd5bef3d9f6bdc6fca9bedf5fa43e"
            "1431143e0b329abd1309883ebc0567bce1c788be1ea8aa3dbfb113be06b393bebe9baf3d122d7f3c8f6b66bee2c83e3dc051023dbc756e3d"
            "e23e163c5d0103be335dfc3d8c19213cbfc6a03d51eaeebc431279be69e81e3c192d9bbee7ab213e907844bd6822b7bd1b498d3ddff09cbd"
            "5e342e3e4ffc103e22494c3e0d67493e3d8faa3ed6e05ebc856f9e3d03b061bd767632be6afa40be724117be08f30d3db84e81bdffb242be"
            "4acf1d3e4ed94bbd712972bda3cc673df0e7eebdd585833e308201beefbe50bc27139bbe7aabc2bdad9307bd7a3b033d73f4403db18c833e"
            "e47c9dbd68bd713d0366e53d6f7bb63cbdfb413ddb27acbd62bd49bdc74236be524848bdcc8607beb27c3a3b3ff149bd109d55bd7cea15bd"
            "4f6b693d6bc2053e3e58043e7d38903deeaec1bdb52c123e932839bee9414abe86e683bda39961bce00a53beedaa92be71a499bdaab7d3bd"
            "44285bbc3642b33e32a9c23d8984763ecd67ecbb8e9693bd51cdc4be1f7a7bbe57872c3e479ebe3db57dc8bc237954bcf244703d7cc139be"
            "b9e9ba3d57739c3a7ab838bef06ce0bd2f67653df529de3c628fdabddaa524bd289d173cb7c3473d779950becc74af3d9c7729be2df4013e"
            "d0575d3e06bd483e29f5a5be42663cbe3ab48d3ef18431bd92435c3ea2f2613e9c39ed3dc748483e8f10efbd23bd98bda9f78abdcc83e2bd"
            "42401b3ea2327ebe0c72153e0c1fc6bdfff5113c56add5bd05bca0be656067bd673094bd56c97f3d193a093e02bb983d2ede24be01c28abd"
            "2e949ebdf58625be6c04b9bc00ec4bbd38211d3e6041de3df797b1bec61fb7bdf8a3c13a8b0b473e7b8b9abca6d721be34dff1bd5aac2ebe"
            "211276bd7eda53be357d943ede320a3e216b2f3da19499bd8b5114bc77c326bea72809bea136343d5d9e1fbe4057d4bc658bc43dc94930be"
            "252881be75dcdc3da870dbbd6c46f03d05236ebe9f131b3ac233073e0642bbbd8981f53d663a4b3e7f97a1ba74cbcb3c92d8253d58ae37bd"
            "995f203ef18e383cfc90c23d0d6e5cbdd99d973dcc9485bc63537a3def5b2dbd5c168b3dc18939be37122e3ef548fb3d61f1b83da8fc723d"
            "26293ebe1a0b093dd86ea4bd8d14d3bdf8bb98bdc625d0bbf440643c120e313d1e72423e839412bd44f12abe294c303e68584a3d91a5123e"
            "f78474be8528ccbc4055e23c8df33d3c27a1f23db11803be5def9f3eca2dc83d0809783dfd06d3bdd5e1073e466023bcfe253c3e24b1033e"
            "a2be63bdeb7cf4bcb1b243be778509be79fd9cbb233badbd93fea8bd5578813d6a5380bd061830beaa529ebdfce53a3e2226bd3cc44075bc"
            "59c9e33d8607883efa6f9bbc4bd08c3dc74c303d69f30abd2b4973be22779abdd974edbb926a703db84a173d444cb2bd9583853d6c4e42be"
            "b5c854beaa5620bedf2f313eaab601bd3def85be526b23bea65614beaee51a3d8432963c49c69dbc6e1e9dbedcf3dd3c8be3db3d511ea43a"
            "57054b3d966e4b3e1e0b4c3ba6fac3bdc7e592be4e50babe8ecdffbd424a0cbee121f4bc55873a3e67c1f13de80804bdbca030bdb305e3bd"
            "353d523d076ac43d512035be4ed18ebe7d2e1b3d4b3e893ece0de4bc80f3dc3bec35943e9d6d73bd035596be958b4f3e8d5bc53c11727fbd"
            "5415bcbd90b75dbd5b4ef43d5a50acbc7bbdcd3ced5aabbef515adbc351d84bdf757f1bca9307e3df28c673ee57f4e3cf20099bc9a5b8e3d"
            "58ef893e5bd086bdc35a23be5357ca3dfa7e8bbd01dc1a3e03e1a13d4b68583d72f5003e3906ca3d8471dcbda52d153e3e6038be7043713d"
            "80a5433d1f1253bd17c4603d69d8cdbc921b16bea77f123ea6144c3c55db2d3eb21c2e3d9c71a13e01f924bef1d9183d91039cbe403c42bd"
            "94caacbe52d6d43d4f2416be4ec140be76c45e3bcf63b4bee98e393e0aee07be516b2abd18d623bd12ecbe3df53de63cb192bebbe58c193e"
            "6ae3293ebf1dcf3dcd140ebe816c0e3da4b7dd3cf4339abd38b6303c74bb0ebd711128bca460ab3d069f093e2124b03d6f884e3e6aabcabc"
            "c2d4a0bdbdbb7dbe35740b3edf90aa3c0ac8c23c3f3146bb7854003db882dfbef3676b3b04098e3d84995ebe6ebb0cbe53aeb43dbb29d7bc"
            "d2520f3e50f86ebc6d0212be2cbbafbddc2a91bee5b1b6bd047a7f3d781b823d892de93df7797abe4a77eebe493c243e74858c3d0f41eebc"
            "486f7d3c9a3204bcbb9be4bd8e255bbe4c63f4bb9d2eafbdaa6aa03d3ba6873d6d64193d10d498be63f5b2be987152bd25cce1bd385a193e"
            "fb5436bd056ec7be0fa45b3e69b881beb23fbc3c218d2abebd58083d58e5463d7672023d46cc0c3bd93855bb253fbdbdf875c9be2b37073d"
            "cd79aebe65749abd6997273d5fb5d13d6aa15ebe4574453e0f7a99bd35f4b93db12500bed1f100bb320cfe3de6b2cc3dd2b45b3decde7a3d"
            "5629203e2f74e5bca91eb9be984de33d7d050abc8e124a3d5693143e8b10863d3c2a833dd710de3db34fccbd0f4750be064d7cbdee2260bd"
            "d784a5bc9da5e23d1db5b6bde75206bdc749a3be366a74be43db65bdb552e4beeb230dbe1a6abd3cec4e22bedfdcb5bdf950d83da4b8a33e"
            "178a05be151b7ebe5d5ea8beaaef1ebd3a013bbe74abb73dc8db6c3ec40a053e03ede3be3bdb3a3e855d3a3e61291abe2056f1bd8509f7bd"
            "d342823dd59a81be2fa0f83c420ad6bc75e7323d0992a7bd593590bd24bc9cbdb206523e1fcf81bd5090d73d93b4f93da90b6f3ddca08bbe"
            "880e8c3dfc8980be3d57c7bd202668be63798fbeb37e553ef29192bee90a40be3dd6a6be3ff61ebfd3e4313eeedaa8bdbb4dd63ce9d68b3e"
            "e015d03df8560a3e80b2903d476d4ebdcb4fbb3d7c40e33dc0950bbe7b9cf4bd81def93e42b30dbfd0b2363e3084a73c77dbf83d13d1883d"
            "05dbd13dee7b9ebc45a7bdbdf0e4e63d12ab18be7f24b7bdbcd098be116245bdf736723e49999cbd2593c0bc47c7bf3cdc9dadbe0d7911be"
            "cc83e9bd9736a53ee68fea3c136d45be92813abefc56a4bd8b11433ef42b52be795d253e595206be333b4dbef0760e3ecc573b3d692be5be"
            "1548133da9dff7bd589c43bc36c3a03d44d56cbc30a93c3e75fa263c61a2573d7affc23d79049cbeaeec56bda673ec3d15c39dbe74e3c13c"
            "c3a5d1bd2678123ecd458abd57d74abe352108bec0d4e43c0b6d2b3e1b21523d6cbc2bbe103a833d7372d63c113b3a3d73621e3e25c2113e"
            "4b10debd4bacfa3df3ba523dac18ddbd73a7a7bd5c391cbe8a1dcdbc17bea6bd25e12a3e12f3093e6ccdadbc0a7a0abe1aaa3ebef350873d"
            "2d7a82be8f5f81bec50f113dfa8423bd59c992becd4d5e3e466087bef87bf3bd9cddcfbd2ec42d3e3b510c3e968033bfe84e77beb69c19be"
            "290cd5bd5756aabdb807213ebf67d2bc0ea666bd0d4483bb01a39cbeecd6cabc8e932a3eba24cdbd152c9cbec9be4fbe4587e53de7778fbe"
            "f17b19be22b4ed3adf4d843d2e8f493dcff6c93d4dc0383d120faabdad18793ecf193b3ebf06073e1be0993d079081bcb47e95bde863c63d"
            "a1c4fe3dc598903d5d6fb33cfbf5423ea3d6503e7880fd3d6dc9443ec5b5a2bd1719503e33c639bd3a0612be6a10343dbff80ebe013f063c"
            "0b7d90bc4dda30bd6fa7efbc9ea89b3dca11e83def32c53d03673bbe7f06003e898d033d769f17bde9283fbcc911433cfee8babde41f0dbe"
            "2e1cc1bd9b317cbc0cc4b9bcab26693eedb1c33cd061c2bee49a18be24620fbe4f80a93c8405e1bddc254f3e4e394d3e673d173e7c30913d"
            "d9029bbdab11c73bc30294bdf49905bedeed023c0a83eb3dc3d18ebc60b7debe8f3a0abe252bc83b36dd17be11c06b3ef96d40be23c9a6be"
            "6a59133eaa2e06be3d78053e2012fb3d30e27b3d521ad1bc4db27bbe212daabecd0e283e901715bdc9879dbe178cba3d627343bd5ea783bd"
            "4301e9bc6e13853a4b10033d5fabd0bc4e5c96be48cae93dce5a8ebe5d76b6bdf2ddc53dd1cda1bea8c2d0bd141f65bdf034b0bdc54ce03d"
            "9b4fd5bd086e563eeefef4bd883e25be3f6bbebe68fd3b3d6819353c6562073edd4768bee2c933bece1a03bec6654cbdad218cbdfeaf2d3e"
            "d84f6abe881213be91a617be71171fbe10c03a3efb9430beeffc443de56f05bec990e1bd498695bde6c5aebd17d310becead09be6b79ccbd"
            "8ae6e9bc7eaf4b3e1591aabed9a629bed3646abed2ed813cafcf82bd35b7a0bc7d2d04bed4710c3eee23debd2df119bcacc75f3e049d63bd"
            "dd3cf7bc3997ff3c5b87183e6ebb363efb8c273e84e9993dfc21f2b8a288833d0dfef63da2238c3d3ab5bd3b0c2244befab183bd3f5da6bd"
            "03f00fbe746ab83db89057bee3af683dbe6c3d3ed7bfca3d3d48bebc84ce4d3df95e62be9fd93ebc413584bd43c7953d4af5b7bce7e5e03d"
            "8c2eefbd82e4f43a272465bdb4c936be4e4099be9568623e27ba6abdaae1ed3dc8cd92bdab470cbed9103fbea3d247be11f2863e87c51cbe"
            "676a9abec32db2bda025103dd22fbb3c1af492bef0a194bd9576f5bd58593bbe26c42e3e9ebfc83d95c748be79c111bed2072e3e380a37be"
            "34bcc0bc0f6d3b3e32dc3b3db21020be49aa923db367433d9c60a7bcec004ebe930384bd5a868ebddc52153d3d28f53dd06ad83d4bbaf33d"
            "cd00ff3c8a4e36bd5444673dbfa60cbebd689cbe841147bebe8c7fbea426913d722f14be1cbe89bd9fdadfbca31581bc8fa2553e0d24e6bc"
            "cd3b093e2eadefbed6885cbdbb10cabda0ba663d9bde08bd454bd5be7782733c3001e73da17e2fbe1f31f0bd471f0e3e28ff06be5aae803e"
            "32c16bbea26b32be8f801b3e72c625be9b0497befe74913a5da231bc28045ebc9669ffbc261875bc478dec3dd51f3bbea722e5be918dee3d"
            "5f7623bec15cbbbd67c88dbde56164bd86d20cbebb92d6bcceedc1bbb6d1a63d38fe32be9daad33d8d435f3ef594cfbd30446ebedf07303c"
            "364d903d211331bd1fcf34bf156507beeb8e313ebb46fbbd46a3f43d65f83cbef8cafb3db2dcb83d3e18e3bb354b3cbd0633a23d13e332be"
            "3e731a3e3804513d3c0395be44e317be51d5193e4cdd423eb3f4cf3d55e8c1bd08642abd2a3cb73d8a55193e00a51c3daf7fd3bdbe3b7abd"
            "4fb6b4bd0f1c45bd37a906bef06a9abedaebe6bdc113a5bd82ae1b3db5ffa63eabcc6b3d3d13a4bd511d6bbd3ef4233d2616e8be4a695abe"
            "4f2ab0bdda5170be6b1594bcd980c73d8b5487be42409abe68d14fbe1a9e00be822d10bea67047bee2cac93dafcd8f3dd52854becd4c6bbe"
            "fcfea73df1e2afbc186e23bdc9ab833da441263d52e7efbde5cbf0bc0938ba3dca65ddbac80503be639c3fbe5ec837bd8f2e3fbe3de4ed3d"
            "623d0d3edbe89abdd3aae33d628c27bdedcf763e3f89afbdbcf083be959af8bc2de2e73dea51da3dd354c5bc4564863d9cc9f43a5a6c813d"
            "8c40993c809b8e3df89370bd48e9403e676981bd17c3f73ca8900b3e7faf1f3e10df9e3ed846acbe96df7bbe75b928bd1b86053efcfb7c3e"
            "b33d29be99bc07bed00f483d4603973d9fcf1b3eb761ae3d275d8dbd52c4a4bea929cebd3991663edcf1d2bd0b7ada3d5128653eac7543be"
            "e14264be64ba413defb3c93dccfa52be1b8787bcc61085bcb9eb503e329ad3bcd91edc3dc86f9cbe2bd21abe543f55bd2c955cbe1573923d"
            "faf8cd3d24bb953c8116c2bede01ccbc676908be6ed2353e84060d3e01523b3d21be5fbe07b457bd52c6973e7bb3363d5a51873d1943b5bd"
            "9392273e02d98ebe682248bdf4f161bd65e2c4bd4b131abe1c1a53bdbd188c3db90595bd47ad1b3dd0e00a3e8b7e203eea9eb63b5ed4b53e"
            "6fd281bee6d632be69a3073d96ef3fbeae8f8abec50498bebf44cbbdbd6595bd3219523e3aa8253ee4f944bd0b3c10bed8150ebe74a5e9bd"
            "cca6c0bc76e5f4bdec3fe63db4a4093eef36113efee4d53d00045cbcd46a15bda4c573bbf2af41bea79849be625a6e3c13e299bdf9185dbe"
            "28637bbc32fa41bcf669953e09bb5f3ee865f0bb31f84bbe84a799bdddc4e13dc1ecf8bc25a6933dbdcb87bedb34863e76e6cf3d0197c03c"
            "05f50abe904e973eeca001bf316d3c3e17a1c4bd884817beef3c403e3ad4b33dd428b1bda4a1b2be795dedbd1d6c00bee1fb1fbe033e85be"
            "c329e93daa4261bc71154cbed1260c3cbca819bd1dbeb8bbe244083eedecff3df9ef25be5024e93df14941becdc3b7be32f2f7bce95f52be"
            "f998343ee2be22bedff30cbed1283abe23ee923e1727c83dbd9eb9bdfb54a33d1cfff7bc385b1c3e6abec03c7638763ee2efbcbd37c28bbd"
            "e3d498bde9ece6bd5204393d0e8678bd2a35ec3d89c573bec21c64be226d383dcc96403d1b83a83dda6afe3c6763593e21a8cbbdb669bc3d"
            "dc32d43d1aadcf3d439897be4d328a3d9eff33be9b8aa7be3408183ef481febda10bf43d68f26e3c571b113ee7efd0bcd5f5843ad86a81bd"
            "d03e133d80fb313e8e7faabe562203bb905c693d075959bec5a515be53abc0bdb6d9b9bdf4c26b3d3af2d53db425873c2f0d673ef641b2be"
            "e8c330bef2d816be2220c2bd3ad2063ea185ea3d96d4233ee3ec0abe3f103dbd420d28be46328abdf4aec13deafc353e044805beb93fbdbd"
            "d30a1cbe467a07be959902bed08249be5e0cabbd8cfcb8bdf6698bbdc43f6bbd7dea4fbeacf729bea8468ebd97098ebddcd5ebbd1b269cbe"
            "272d8f3e361ee3bda6ffdcbcb3d1c03d6c33e0bcd0d5a73de9958bbd60f254bed4087e3d317946be1b1272bd629a003e7a69a2bd2ce7d3bd"
            "eb46f93bf6671ebe35f7e83d16c4b4bd44f2a03b3e41a9bd47f0bf3c3271f23c4059153e6b5f19be290c583e60b6183d78fcbebe48c36c3d"
            "ba75e33c603157b8d85da13d4dd5143ebda881bdd6578e3c904a2dbec7fc7cbcbbdb8cbd86bb30be48f4923dafba2d3e788ce63d94635dbd"
            "daa6003d1bf4bf3d707255bc584334bd88d4463d396365bd53330cbde32c4cbe7965c43de7d0b23d8b2898bed756d7bdf6417a3d315c82bd"
            "7c83273d268dc53cc68ab03c0cd3703d3ce999bd659606bd276e943e6a502abc4693f6bd493b35bee8791bbe6b445cbeaea920bdafd34b3d"
            "a94965bd13bda13e63eeef3d6312b73c4a67b63ca197873d46a024bcac22a5bdfdc484be99ce053f43d60cbea36e393efd29333eb4b3833d"
            "7438fa3d8b650d3d2adcbc3e382182be8c098abd51a5573ea688c9bd244e513d81cd293d1316b63d9d5aba3eb99a233d29f3aebd9cd7863e"
            "68ec01be0948273d23c183bda27efb3d5c9e973dd677513ed66fccbe94a493bee1551abe6324fababf5350bed21db73dd263123e379e7f3d"
            "52673a3e141ee7bc25f41e3e5c352a3e9cc3193e8726513de00d393b10ec0ebef871503e2ee2b0bd93350f3fc2b99d3de71c3dbebe9a8a3d"
            "47deab3ea58208bdb164433ea90a2fbabb7ec03dc76aacbd5fb2ffbdd5415f3cc9f71fbef55c05bed29f26bdb0920cbe6e6a9dbd50eec03d"
            "cbaa40bea678623e0ce747bdfc7b9dbe6f778bbdc082bebec31745bd796810be0fc5173d09b813bea6b385bec5fe02be455deabd34d945be"
            "2af755be448a0bbe1eeeb63b7eb6e9bd87a2e1bd2e9457bd500a1fbea2739fbe7efa07be2e2a81bddb79f8bc7aaf90be633c01bcacf813bd"
            "b8dccb3e11a807be1f7d45be4b9a70bebd1b23be9a7ea23de09bd1bd1026373dfb4774be67ffc53d9eb601be09b71b3ded6513be7b525e3e"
            "04e9fdbd8bac52bda7a016be36d9893d263049bc8d1492be750cbdbec8ea2ebd5cd047be39ab01bf7862603d8868713e0992783dd5c50e3d"
            "b3cdd5bdeb7a5fbee4e2adbd82d8433c92b7133e054788be972fa43df4c5103e5108c73da39bd3be2179ed3ede514ebec36f4dbebe4abcbc"
            "6f9cbbbde1a612bee886f63d336b43bd208be33dcb395cbe327368beccd65c3d5b20c93ca653e1bb1db404be681b38bd5d6d593e8d8c383b"
            "12ca94bd580bbd3e1283ba3db35983be4827053e901283bd2edb283d79573fbd1345adbdd10627be62f7133e013c013e6ee4c2beb6517f3e"
            "e3a36d3d7cb19cbd413e76bca28a5c3ea199913d53838dbed1930abe7066723b0700233eb80e033e2c5ec7bdf560923db2a4dd3cd06f03be"
            "94801f3ea7ad8c3e6616433ef10920bec4e259bda4634c3ba00e0f3ef4d439bc80e1873da75e98bcbeea75bdfe1fc93d2b8e65be0a7c33bd"
            "879e1c3edd7b13bd9b365fbdba4b2dbea26b0ebff6becebd079eacbd76e3833d7496a1be46ea693e61a3a5bdfa6ae33cc30ba53d06c49fbe"
            "2d4451be3f58dd3c1d9425be77973dbe89644b3eb20c8d3e24cc62be2cfeafbdfbfe15be4c45763d753987bebd4480bdc4626ebe5c59553e"
            "cb8f86bdd3e0943df495643ee01f97bdb09180bd16f761bd7e0726bd3e0981bea7a8bfbda3f2243ec12bc4bef721303e6a52e8bdb872a0be"
            "1a2220be64aa18be2ad1553e6a811dbe9acfeb3d80bdbc3e0e8e833d59e1bf3d73b23fbe1ab088beec2171bcdb66063ff413fbbb88f5de3c"
            "49c384be4803e53c90522ebdb11594bdf1810d3dcd08503dc682cf3d0c09483d2dc1c4bde825d8bae95a31bde18b92bcd205063ecca4e9bd"
            "2f6709be50df1a3ecb7fa0be2591333e0e08f93df012173debeb82bd793d72bd6e4ea23d00f3c0bd808f40be07d1b73d20366a3ecb8b8b3e"
            "3e71ccbd41a0303dbe8920bdba7249bd4411283e06640abc667c48be676b4c3e295ea5bc8c7db73e6a9fc6bdbc7a33bd3eecb53d5ebaf6bb"
            "13362bbecd24223eda77aabd4f0ae33dba81263eee50b03d66f0a23d17537b3e1d35d13eae5acd3da42a4a3c5991e13d20d762bd9496a7bc"
            "acd2673dff19323db64603bef09cc93c3c204abd4dfc8f3eab35863d1319213e5843353a896dc1bd4af3efbcce25b3b8a6f31e3e4a8c903d"
            "58810d3efeae763efe0dab3d980bbbbd33b803be1ff0d4bdfd4601be4f108f3e847101beb9bad63e0002603eac51303e62fe7d3e2e49dcbd"
            "0d97a83e310f75bec18d3c3e45f584bde4f443be961b9a3e04d1f6bcb909073e4fd60d3e80d66b3d96235abe8a29f43e18592f3e0ada2dbd"
            "063ada3c72e4713e9ae8143ed9a5b8bd066636bebdedbbbdc81e163e9e38a3bea5ec023e0e9c293cacaba2beb8eebf3d822195b9d6d584be"
            "c9108d3e48192dbdb5392fbecca7bf3d188b343e9e976bbe8248bc3e93a5dc3d4ff2cf3eed10113ee445843ce32b233e5d81053e441b133c"
            "369b8e3ebde3a33cd8c174be4ba391beb6af943e1a5d9dbd8576b7bd540865bd643f313de44300bf4cdacb3bb5f5913d2835d8bd1495b9bc"
            "acf9a1be1997003ee2997bbee83c88be70ae4ebeab9c58be856d94bd1b99c5bbbccc2c3c94b2c93de505a13c0ab489bebebfcbbe055c8dbd"
            "55a1b33dab8651be827f263e3836dc3cb085ac3e9180acbde4e769bd1dd980be16d798bb97aa87be1e9d763d9ae6403eaec397bea29ba93e"
            "70e8a2be34e7913de7698fbe8a0954bd4ea216be66534cbe23908cbebc5cef3d112526bd499a2d3e43caa8be6bb2b43de7007c3d029126bd"
            "801cd2bdfd009abbaa81643d52a398be6749513eac0e14bdefc49a3d77d8c7bec298d3beffe3e63cdd5e2d3e9ebf043e198007be347967bd"
            "61b0313dfeb6c1bd0f67163ee9a95bbc17dbb2bd89d0b63d2226673e241930b9e5c20fbf86a69ebe3a8f933d1bc30dbbbc66bcbcc63aefbd"
            "b286f8bc556a8b3cb64acdbebc3cbfbe3278ffbd99029f3dfca8fbbdd7b0d23d9799053e82b2db3da2b886bedd0dad3d330389bec7a63ebe"
            "70cf913d58f7933c9a4adcbd8993ab3d3cfb173e4e2e1b3c84f4d6bdc3a15dbee8b215be06485ebe25dd07bd8fc3a03d051bbe3c7f04ec3d"
            "be23edbd641120be10df213ce476013d4c2a0a3e7f5f10bc763a02be4673d83c3b501bbd30ebbf3df96c003d20f8b3bd5163a0bd60d761bd"
            "e8c77fbc15bf393d0ab528bebfc037bdd922833e690124be921207bd30e8d03da8cb9cbd616078befc3737bd56da893e4370f63d90fa0bbd"
            "2517a93dcced04bef00f393db34129bd1398173e18b9163d57af553d3fb6ab3cc8cfd03da39fc8bcdb5ab5bed0303bbe73e8a9bec586453d"
            "8cc5fd3d257982bdca007d3e5270cfbc567871bd9cf4653d65dd19be305094be205ddb3d4b95ac3e0b322dbea7830d3e5e8b3e3d0798a73d"
            "6727ba3dec5cc23d949a64bb835337be13cc923c38b4963dcced7bbec0b51cbd95f109bf8e74143d71c8d8bda81713bee0fae73d9477ca3d"
            "23b2333d2cde893b36bd133cd05d623e455f803efcc056be32d3483d3c3b783aeffe0dbe89fc3fbee9ad19bec7c6313e9e4c2fbe73afb13d"
            "72a4663c0bf614be74e64bbd8a069f3c8390c83d10721d3ee32d42be8d8655bd2980d0bd2ea9a63dd2b577bd5fc8ae3d9b10b1bd3fb3ef3e"
            "6cf1d6bcf6490e3e2d0db83d2718c6bd4201c0bb2f2c04bdd06b753dcd5906be4978fabc2a29aebd3039353dbe86f13d9ecf63bdd8bccd3d"
            "243615bb67f4aa3d40a5f73d89bff43d89bb0f3efd24ca3c0fc9ad3dcde272bd6a3584bd3a956b3d0dd199bd63b094beeed0423d5765d6bd"
            "e664a13dbd6bfc3d012fb33d15e880bea164263e01e4ccbd5e3aa2be24ff8bbdc5509d3cdcbb0a3dc0d0373dcdd0ddbd250b903ded53cbbd"
            "9e69ba3a1059ab3d162414be68fa27bee61fd73c84d213becc17dbbc7fc10ebe4503243e2054ebbd969e3cbcb3a2513e2578ccbc7f7b523e"
            "fa32c43ed3eb0b3efe0f25be0a14d13d5e95993c6b0c24bd42ce213ede65cc3e281a0d3e2e01253edcb6e83bf2a1eebd1aab48be533a28be"
            "a5dd353e439c80bd900e723e50c53c3b00ed69be5ee159bec7a882bebfbcbcbdccc39ebdbb5b183ee28f403de1fd0d3eecbfb53d342b05bd"
            "39193b3ee9e0343b7a08c4be7fea35be4460eb3e0bb689be2810cabd30855fbefcfa2fbe7f723fbe6b380cbe5b45d93c62581c3e837e42be"
            "31df6fbe9e1dc2bd23cc3cbded28f03da877ad3c93661abef01b943d4a06733b1c499abe093fc13cb2eb09bd9af4e73cdd25003eeb84823d"
            "a0a215be86fd3bbeed67e6bdc8ab823ea2fd33be93cebf3d0626973d3f980e3e490c8f3ee676d33dcd28d6bca2fe173ec38f06bd424e8d3e"
            "b4311b3d972e443e3caa9e3e1ce11e3d85ed7c3ea51eab3d2a0bebbc3ef56cbd8a4a43bdb0d280bdb4c0be3e6726e23d46aab1b913da183e"
            "d6d81ebebff9cd3dab5c53bd0078803d3528c4bd1c4a213eb7b3d2bd74da1d3db0c98e3e27c4003e56cea3beae69b43eeff09d3e37a7bdbd"
            "f46a2dbea6c0063e2ed8713d60f1aa3d1b63723e5e94a7bd9de3b93ed4423b3ef16bf23d394a25bcbc67343dc9019ebca6c3ae3ef7a4183d"
            "7690043e2085283e3f9c6bbe277528be9a5b503d8dcce6bdbc4280bdcf7a95bd508d013edd7ccbbe2e4babbda59b423e486952bb584abf3d"
            "187dde39967a333d5b89eb3d36b559bcec6e793def6b0fbe7d1d84bd8dc380be9c007a3cde976dbc8ab8a63e0be045bef6c2523e7a1b4fbe"
            "13fe15beff0f063ee8b52e3e7a2635be4948d2ba4b31cabca205663da5a6163e39d9553ec2e96a3ea98b923c062c0f3c6f6b0e3e82b0983a"
            "a7a99f3d1eb7813d2d08cb3d8685d2bdc559b6bde30b30bed3af923d7cc76cbea8bdafbda4e3003e2c70093dfcf8923b2aa75a3ed92448be"
            "de5bc13d6e756d3eda53b23d6062e6bcd8b53bbedd42283e7f894bbddbf8edbdb86a7f3d3cba1bbe5e00a7be57c4be3e057ab4bda66f113e"
            "81fd0cbe2efa913ca34f153e2741e8bd1ce1103df8ca5cbe27b1cabdb7708cbd989d6e3c7d6fdabd826dad3e0d67e63d0e4d48bed55dbc3d"
            "1a6f583eaf7487be52d5d9bcb871b6bcd1890fbc2d6027bdc986b63de17f0f3c2a2bd63d6c72b53e8a703dbedf59c0bd38cda53cdb4b123d"
            "fab868bd49382fbd9e7bfcbb93b5673d09e14d3e3bb11cbc33f30c3ee990523cbde4f1bd171f713da5c68dbe7282c63d2abcaabe5f1c89bb"
            "1a27efbdc842b63c8bb71f3d35db1fbe5f1499bd9a11e3bc500ebc3dc934a13da3c675bdc00e46bd71d7ee3d30d4473dd13a46be3430bc3c"
            "add5783e8702c6bd74b510be223178bd85a7413daddf98bdb6cca63d73951ebec0eb5cbd48f3833ebebbb33d1db0be3d2bab2b3e2af8773d"
            "b352d53d8f38b8be665fd73d25b37c3d9568cebdf430e93c3cce413dde5052bf8cdc313edebad83cb96f0dbfad44443a6117213d2aa5f33d"
            "daa88b3e63f5b4bd007d413d725493beccbdfb3d11064ebd4a1f64bda71e2bbd08f5333dcefaf9bed2b230be84bb59bedc0383be5b1ac13e"
            "cc4712bc0b5bfebe744c95beddb08a3d3e8fa4bdd071b33e71b8d93ecf83413e2ff9c5be40161fbe50eaa7be536d083d24d716bef275263c"
            "bb7aeabd01b0a13d6574af3d6813bdbec9599ebc5b6da1bee51397bd20e9e43df79e2ebd2cca30bec1710d3e98a028bd31b031be87d84a3d"
            "f85a323b8416463e5b94c2bbe7624f3ef51cbdbe97bac13c563c06bdeceff63db20f653dd929a93e6521213d9707493e6906783dc545bcbc"
            "4b66393e0c219b3d94621dbea8bae7bce730bbbda6d7ce3daa697c3ee941263d501f1e3edc24013edc663b3d847d23beb4e0df3da50b963b"
            "3b75133eae1922bda6ec40bd3b5f4e3e36012cbe37885dbc4c4217bd8df6e1bea1e2aebda71b9e3e85fa873e360352bde4505d3e0963433e"
            "bdca61befcf8e33d93bff3bcb2f71cbe584ebf3d2f30113e121b9bbdc6794dbdab51a0beefedff3d3a355b3ea27c363ebfa6b9bc7d5f6a3e"
            "f72fb03bdc9688bd0550a53d8691693d4bfe803db9a411bed155c33df4e4883e31c81c3eb5ce573ea942f9bd69d90ebe9ced693e2c2679be"
            "297990bcf023ccbebf65903cf8a8a3bed6aea0bef86e0e3ea09da6bee4bc86bd222195be219b07bf3d80003e780a513e22d6b7bd63c28b3d"
            "b86d97ba54146b3d3091493d1c643fbe14543f3e6cc089bd70de81be22858fbeee83843e5c95e2bed762f03dbd3a39be30e65a3df41ff23d"
            "5ded3bbd3eead43d826a523c821aa23dc44011bc8f883ebd904f55be58b58e3cef863a3e9fa8813ed106393edb6d2fbd6e78a6bec06a9dbd"
            "2f7835be1e673f3e9e4523bd9bba49bd9c4d9fbcd8811dbee8bb403eaeca94be641c3e3e41e46f3e92f7dd3c77a3383dd1dea8bc2ffb45be"
            "5830db3b3432523d8aa5a33c7a7415bc029ad9bc8902733ed16c08beacbbc23d1efd543e4c7848bd64d9b63d6806783e56abafbe0a77ec3d"
            "67b0093ed9c8a03dafa518beaad4853d47e746be6ee905bde266cd3dd6125d3ee47db9bdd7b1613ed8077a3d4792efbc2a10a5bdf0c0c9bc"
            "32b33abe8105993e9ba8e83d12bbfabcd82d05be860912beaa3f8ebe7f6d3b3db054303eaf5b87bdf28e5c3ed42ab1bdfbce86be6424d0bc"
            "e49b46bd7aec5bbdc04c2bbee48968bc5a568bbef88c0e3e105c08be868004be71d500be43d5003eae734f3d7a8762be778525bc0be5d1bc"
            "10ea4c3ef29453bd0ee7103e369c263e4e9d1d3d0c7f983c27cf3abeb44bcb3d83e5453c90e3cdbdd35b44be7a3964be1e0c5e3d5b555b3e"
            "b8fd2dbd8cbde6bc57f6d8bbd5cc7c3e7a32173e87ca843d6d2c8cbdbc30563e2132233e7a54803eb8e82a3e10dda2bd74174fbe6f75b7bd"
            "1718923d9cd8a43eac49f03d4fea3d3d43108a3ed247c1bbd5402a3ec26dacbd26f3293e04a227bcdd73b2bd88448b3d03ece7bda14e55bd"
            "551619bd44b1003e05033ebcf38e1e3ef2f0fd3df36e9e3dc3167cbd8348693e421a023d3e1923bd69ce55bde62fcd3d1c51e1bbf1570dbe"
            "2731033e70d2c6bdeb05223d3b79313e856085bdd2ce13bfa6a988bd783664bb2792b9bd9ea5383c2efe3e3e9bf37a3e49c2353ec6260fbd"
            "e0800ebd35368cbd9f3f703deea1b8bd72b894bd24ed953e5f393fbeff41ddbecea655bc26c017beea16f8bd6cddd83da1dd81bd567a82be"
            "3f309f3e2d7ababc0d7e703eef01543e00ee093e5ebb753d9e1774bb0c9281be648b383e4431223edf5397be73438a3ea513bdbcdcfbe6bd"
            "fea7e4bdd00d293eeb51fa3db9afccbd0c464ebe9ad0453eca45dd3dbaa45c3e8ddf253eb301a13d7753063dacbe073bb7f1ebbc355b083e"
            "2b7b95bebd57983e9bd9863d2ddae1bd2e2185be4db6213e0b3a01be6a97af3dc990d3bd19515dbe5d44d8bd892ed73da214e13ca2e7a53d"
            "4d25e5bdc9e1153e9c76d43efedf26bdd15d27bcfb5a87be5364eb3df87f3c3c2719303eed38b6bdee9141be1657fabd1035c1bda5e44e3e"
            "b4c6e53db3efa83e4daa0bbe1d5f1cbe06bccebe58cbdabd5e861b3dde8e643c08e65b3dad65153e5d070dbe6168f5bd3022b13ed781713e"
            "5503bebe39a94b3eb6657f3c2786643e51aa543e173f513ebaeb6e3dfae8cbbcd466933e4040983d8f7d1bbe20fa323dfbd889bdb821e4bd"
            "7612febd2b41b73da00b66be8a882c3e36a5103e76f0703e8e6f063d861a3b3ea88c883c95d3803c06c19dbc41a0793e83b1d0bd1564a03e"
            "bd4ee53bb7d74cbe1a97c83cf42d04be9fc811bed0d68a3d14a9913dd90b6fbe756b863d8dfbd73cd123a2bdaaab9f3de298f43d146736be"
            "7632b5bdf89f8dbd442b603ece7d5f3eea995abe9893a4bcc32077bd3a3098bd3e789cbd421299bc05a4a0bdde85d7bea2914c3d04038ebe"
            "f6e512bebf4b023d8b71ea3d9a1e04be2391be3a9b75333d14a06c3d55acd13d4e7b1cbd133bcebdc24bb4bd6d0df13ce0963b3e5472163e"
            "c93cf63d18e49c3b452f00bf0341bbbefaea0dbf10b2e8bd12b1eabeda81a23d13b599bdbd83f2bd4ee4a6be15581abdf123583bbcc0c9bd"
            "ead49b3d3c9b843d381228bd8159183e6d052f3deac306be7d0b2bbfffe59d3ea417f9bcad5dacbe0fd26bbe529cbd3de77125bd1f55103e"
            "3fe5c5bea00cd43df56b7e3ddbf279be8e37fcbeb5c53abefc31b1badd49c2bdad857ebd18544e3d5e07133c931a4bbe45e2c7beb7c03d3e"
            "4fd282bef7253c3ddf02d5bddbc3abbd44e6503d02d758bebd663a3d789fb6bc6361fabd9f58543e2c998f3dc530da3de44039becf6e7bbd"
            "f8e6bebda816b2bdc96b40be10e5fabd88701b3e4092ae3d0bc6de3dc4f583bd7fc26fbd9891953d7b8f05be297d26bd5934943d76a9f1bd"
            "e844b33d7ae9f53d8d2d93bee8fc20bee114883ddab3383e2962083eb25e92bd08b347bccaeded3c4f2f0a3e9d53d73d0837cf3d384db73b"
            "654b6abde73b1abeede76bbe189124be7330abbdd6cd563e50ea913e41d6623eba25f13cb3f6633d649a0e3e02df643d1c6db6bdf857bdbd"
            "ad2e5d3aafa6d6bd3b47223e2f37d53dd66e99bc14a4efba84a765be8e4621beafea1ebd14c4b3be446e3e3e78d3943d7604fcbd03dc1ebf"
            "524b743e8409b9bcb0383ebe7a17103d9d2f863d371192be16f9aebc0140073e425b563d6f1f4dbd590bfcbd3512cbbd62352a3e01f52fbe"
            "0b12cb3c404469be8db4753d9a52423ce9feb5bcdd5695bdb43604be4f5116bed1ef42bdb0a5033d0b991f3ee5000d3ee0b537bedcc3af3d"
            "a9619fbc688f84be2c2612bccfe5443e5f4b10bd3312f0bdc6b6e93db29be1bd2adeff3e10ecb7bd346699be3a8adabd8f8a423d04d1ae3d"
            "90f6c43da2d3fcb94b60c1bd1153283dca92973d60013ebecf21fcbdacfc3fbe844dc8bdcc48163d443a2abe4196313ed9c787bd9fc286be"
            "77159cbe8b97b8bd1fc91fbccbc5fdbe3a61cebd58db323bd8178b3d95fe7abdf1ef4bbb46259cbe0f384abe9b99c5bd418ce6bee4a1e43d"
            "3cc4673e7da8263d1cd2fbbe523149bd0c60c9bd6efe013e38494d3e95bd2c3e561862be436bad3db1df803e094c233dc72548be47a4543d"
            "7352813d3dceadbe3d9f25bdfb08523cc02969beca6e603be6f2a4be297a3c3e9d4afd3dfea581bed0840d3eb57c273cf3fc41be98e95b3e"
            "bc131cbd4e0e04bc441513be304aa8bd2eecb3befc47a4be1333f3bcf8b3e5bdd7d0203e5528633e7472f7bdfc15a83eb8dfdf3d42a3443d"
            "eb50c5bcc4996dbeb9cdf23cb3dedd3aead9823d859cff3b37a5323d879115bd4d7061be7af71dbeb2b276bea5df3c3ee11990bd31ecb4bd"
            "8f04793eea48fa3cd30c1b3ee7a7253eeb75acbd8b3dd1befaa8823de39f92bd0a9d05bd31fd053ec90f193cb1b1803e90519c3c4598b8bd"
            "e8f120bd59aab53ee9ead7be10cc353ed3b84abd0908e1bdab84093e69f1d13dc6ea8c3d53d5a6be8062dbbd0ffcf9bde506413e58ae33be"
            "613bca3c510f3f3d2f6b463d180f61bb0d7d803bc511babc7a4740bcd38937be91723f3ea7e8dd3e2afc0ebed520c0beac130d3d24229cbe"
            "9150b73d118b6ebe012badbe8964503c960d623ec5b8a13e2eafbc3d6442793d9c264b3df62a403ef34319be955d223eacf753be2c4a4c3d"
            "706a9d3dd0851abe2d6e53bc99ed83bd877b133ed39b30be0ba2eabdd2761f3e835f913ebf73353e79ab0f3e22217c3e9a3a813c1cc686be"
            "d365e3bd70007d3ccd12c5be9ffaf63d499adabec3eb9ebdfa14dbbdf88490bd87eb33be8916323d22b9cabcd4f31fbe89d39bbd245693bd"
            "413d81bdab47b1bdb1b012beda58353de458f9bd5adb71be783122be9b21813d02e793be831b49bd31b12fbe986daebb90da4c3ee0939f3d"
            "76524ebe8a654ebed2f78cbea124173c3cc0433e8c4c973bfb21453e52ed5dbeddb7b93d7a35e73d63b004bc28c4343de7e0ccbe063521be"
            "d2167ebecb70e2bd613d06be15555fbeb530fdbcd7aa03bc14ade73d8d21a9bdb40dd1bcbd22edbde3301dbef3fbca3dc818353bdb624dbe"
            "33d0823ef83f133e1bba5ebed2516b3d44572abd4866743e972d94bdec33413e906b92bd37969f3c7f056fbd9b6b86bd8cb5eabc25ad303e"
            "c1d7093edf4bbcbebf03783e7a928ebce66c253d693fa33d2c02e0bc1e21153c57dbc8bc2599953c8cda403c320706bd30fb84bea6645ebd"
            "506613be5f3bca3d67d237bdbc944d3e5913e93d0ceb0cbe92f783bed2b0c33e8563c4bd2a9ebcbe240601bd2eaff5bdbf53ffbdb0ecdebb"
            "6d0aaebc39b3dabdf56e40be988d333d8521cb3d0e3836bd3209b73d98640e3e85c5d4bc485c163eb00b53be754828beca9643bd6e26c3bd"
            "045c873d2759643d4f69dfbd8d716d3dfe13abbe574b13bee0a4073e69b15abe009343be68f093be55907d3db45ae9be51d9fbbc4f0b313c"
        ),
        "<f4",
    ).reshape((140, 64)),
    np.frombuffer(
        bytes.fromhex(
            "cc5f95bdf28468bdafc24e3efd70753eeb9b933d4568203ed2eadd3db3a303be273161bebbc710bebbbdbdbd8ea8073ef389a4bcccde033e"
            "b414fc3d818cf23d30df4dbe257486bef4c022be36c765bb869637be0164993dc5b6f13cdd5dae3d9b27f9bd6b55563eda9c2bbe7b5a73be"
            "db47e23dd72240be7219bcbd8bc6403d1efabe3df498c03d02f98abe757bcdbe4aef95bda0b407bd4d36a3bc77fc3e3ea1afee3d2ca22d3b"
            "ddbe07be8486f33c76ff99bc1bf5703eff73ecbdecede7bdb164d5bca068c73dfc41cf3d150e353e3189463ed343e9bd216af1bd4ed4823d"
            "17c6a43e7737ecbd9189443cbde0a13d038e953e109571bedc410b3ecfc8223d"
        ),
        "<f4",
    ).reshape((64,)),
    np.frombuffer(
        bytes.fromhex(
            "d4a0c73cc9fe993c7e938ebeac48b9beb34a23bd9db2edbde4438bbec8beddbd00e6d9bee1373fbd502060be8ef1aa3e500fc93df25e32be"
            "f3db1cbe270fa6bea93892bdd0bee0be677c443e99d7683e489f41be378c08bccebc90be183a1dbea3f70bbeccdcc7bd3ffb0f3e7d5c55be"
            "c292c3bd4c6efd3debfa34bde1c3c2bc5e8452bd0f4e4dbcc52315bed312afbc9b9652bdafbe2bbed6c52dbc610d93bded2452bedbe41b3c"
            "352d9abd3474fe3b35425cbe2da754bdee5381bdc442c2bd26fd073e12f2c7bec7ef1ebd376807bc85f0cebea1f36dbe0a2aa7bdd897053e"
            "43e23a3db9fb2ebd15331bbdd83f2d3be9c6943b582aa73b87a3543df909be3b968cb3bd4374dfbd79c6213d85e9493e03d91abc82a7e13d"
            "c653553dfe4f4a3e3bc8afbd5dadb1ba99925d3e37ecb9bb9f6d133ec02fa5bea683f83d0f8dba3db57583bea5883fbda546ab3dd796823c"
            "e610383d58f6e6be9d7518bdf61facbd7969c83d0a4f83bdbe91b3bc8bd7073c261439beab28a3be0105033edae4c1be2d047f3d41152e3e"
            "593304befafd3f3e95bb0fbef9b9893e08488abe4c4848be61010b3e910316bff7dad93d21e2a33c1413b9be692973bdae7a313dc7482cbe"
            "5c98293c01365fbe319f1e3d469380be979f573d99fa893c538c31beb128c93d02cf8fbd05660a3d70f5903b4ef4323de601223dcd31e13d"
            "4be58fbdd99cd63ddb39ad3db657863c17e2fdbd889365bd1da1013ee65187bd13f2313ddb64643c562112be2ae96bbc315709bde4a766be"
            "6c64473dd18e1fbcd9271e3d9696d23d6ed6c6bcc06aea3cf2bc9dbd1cfb943d84109d3dfe29203e7562eb3c562a5f3e34418a3e23b8173e"
            "492031bdc83bac3d15c1d73d75f2013eff47f23dc706833d1e8b353ead9989bdd2a6f73dc667613d030e20bd46e1a63dbd76163ebd3071bd"
            "64608d3d59500bbe66034a3dcbc266bef24ec9bc6457713df03fdc3d21769f3cefdcd7bd41222ebea1540a3c2a5f33bcb9c0cfbd0edc073e"
            "dba9c8bd6f91a23d017a04bdb6fcaf3de8875cbe41da21bed1d9423dff09cebe98f2c23d0f2c743d966ac8be40018ebd56f851bc491138be"
            "bb53cdbc984ec23b0be9d8bd14a99c3d602b483e327415bd71fc65be78e821be90feb1be4124603c3c7cc9bd8c3e2cbbb058a73d2e6726be"
            "ac9fa03d90033cbe83aa57be31d7a2bd199013bc09e6023e33d88fbee39ddabe38880dbe0cf208bed097dbbe328fa4bec1c519be98dc383e"
            "31692fbe9836ad3d1d4623be429d9f3dbac8133e03d0fa3cddf5aabd0e1caabe4238fcbe527f84be5838e2bcaaf252bc5c624e3d58bc4dbe"
            "7939163d73a76ebe9af029bef9a3e83a89489cbd1444c9bda9d063be9fdc1dbfb06f09be821b14bd92e524bf928c6ebeec8df3bde6560a3d"
            "ab3e2cbe99ccc9bd34b70ebec73f37be8c75b23cf5e649be935dd3be9c83b7bdce487abe1b4f0bbeda1c34bede3069bd9ce0163ee42ea1be"
            "e2a48ebdbb2eb8beb9e33ebee3927bbee80d023e733e023c624d63be74a222bd33bb71be1e2f3fbea118903df8dbb33e12ed80bd6a1ff2be"
            "8137283e8af2d43dfa4124bdb65f54bed71415bec1751c3e8b990fbe99bbe0bd79f803be0973123b4fd8a5bd38a545bd55e75a3d6028163e"
            "598fabbdc09a023e40e41ebedfcbc8bd2d0ccebde50a823d74fbe33d6c426bbc2aacf83d2553b03db7c19abe779792be5c18983c0f01f4bc"
            "30b16abec6b8c8be466798ba8a8f7ebdc3bebebd5a8e9bbd7a46e3bb2df18e3d9d5a9c3c70d664bed2628d3dcf4c9fbe8c067cbe93c4a03d"
            "24883cbd505284bbaac4a7bd246d883e42ce98be8571d3bd036c13bdd79f18be437cbc3d3da04c3ca166cebd5c98003c6be629be3c1922bd"
            "2c8ddebd6544ddbc6d388d3cf7c70fbfe59683bdcff7dfbc3a768cbeb911593cbe79ea3c6c6acebd9268be3c7b70e43debff82bea39090bc"
            "405e3abe3837823dda836dbe535102be1ae5f43bd9020bbe9dc2f63de71d8a3d7d46393b3452aa3dbcc032bea7aed0bda6ff3bbef8d1cebe"
            "38a86cbeb8a46abee1d6c43d714b5cbe64e64a3c216f253d11c724beb107d33dc4efcbbce1dc78be669e91bc280955bed3a256be55b3163e"
            "dc47ddbd20f9d53dba38c2bddb6b163de00682bd628dfebcd37ab63a72bd2dbeff2b0a3e5e63a93d0fe145bed9a288bd1d802ebe93ee48be"
            "b07126bef4dc8fbd8c0b2bbc7826403dfcf8293c9bd4823db17ab13dfaa1823dd51a52bc32b0af3d1d2fd23d17923c3e975ad6bd24e40f3d"
            "2f8b01bd7ec5c03d51154dbcaa32dd3dfc73e63bc7421bbe0246353e2a55cd3dbe81163d62958f3dc47bdd3da5fe58bd139818bd9c5659bd"
            "a7b72cbe549c92be9aae6e3d00c5cfbd85c071bde938093c7428c33bf6213b3d82f3a43ce87adfbdb034953d2dd4a3bda24f32be01dab13d"
            "83004bbd683ed83d7a0ad6bd74d3b73dcab35dbd71a98b3dd5f3063e1e8e8bbe983ec93d686ba73d8a6d10be0cb794bd4af418bee8e598be"
            "e16f6d3d013c1a3e8c0e6abee92a9a3d811562bd5fc4eabd21933f3ca42ec1bd97bb3fbed6cb4f3e9259a8bd91a3203ef8aae53decd190be"
            "fbe39e3d89eeb3be9f7235be75039abc3c2abbbc8b53c73d189a8abdbd90553e36ff69be7b4767be3fde203ec08c033e0a4003bebe1699bd"
            "b8c9503dfd46d63d840e0abe6774773e3ea406beb64357be5463103e5a6010be81ec20be5f841bbe980af6bd391f123e526e14bade8649be"
            "1d8fb03cf7202fbec8fecabe313c1fbc161031be854f03be7e1df5bda69280bec2f4f9bd5d964dbec6ab51be4a053abea598b83d616f113d"
            "0147df3ec582913eaeb44bbe2ae406bd198de1bd2eb05cbdfd3a49be8506cc3c4eec86be4450d0bcd00c78bdb968513e3e6eba3ef35b67be"
            "3ac95a3ed05269bec0f0523daca7aebbc367f53b3a44653e11dc94be8b3f513dcafc14be95b447be92888e3e9432d6bdac94b23df46ad53d"
            "b92bcb3dd3348a3e0efdcdbdbc3c14bfb857c13d93639bbe9a781ebe60db54bda21dc9beb2daacbd0a9cb5be7f55753e7764e63c8cfd35be"
            "d80eb93d63e163be78ae66be0cc302bf70567b3eb289483dddea91beb72d833da67818be2df64ebe866202bebaf2bb3d4dfd6c3e1fe441be"
            "c023f2bdfff8753de565b0bdba8ee5bdebc6e3bc0e9b2b3d19b860bcc30d99bd6a8da7be7dd08bbef18080bdb4765abd2e16cdbe7cb6f23d"
            "7c1a6abcb35d033eeb9680be7c11bdbd789ed5bdfb06a1bed547423e3d29febe078c183d0c5a3fba77ac20bf7d6a81be73f890be966c4cbb"
            "4db20a3dab5a973c37e4a1bcd4ed0bbfa3031f3d9f6b4ebd682f69be36951a3e1ce759bd34110fbe054116bd71cac6be9d4ad9bda5381e3e"
            "6675a33cd6e9b93d6157f3bd5d6bb33d903982be68cad5bdd6a8253c7544993ca569193e46c14c3d5d8bb6bda7048dbd25ce80bd4046a2bd"
            "be4523bee2323a3d43bb67bd4e40cc3cbecc4a3d98a801bcd775d13c2a77a1bc2c662dbec3eecf3c91ca8a3d23aa0c3eb5c7823e49c7113e"
            "d1f20fbd3f7a993ea68d593dc560d03c99bb623e486cac3d1187903ddf557bbe4921b43df263aa3cb01ccbbe36467abe60c4073ee807d13d"
            "2fa5adbd2f0ba23c826b26bde02698bdb7b73dbe63ca3bbc887d5ebdfb33c43c0982febde48e3abcbbfc9bbdba3820bea18e0abe8d55f23d"
            "a6e0e73c6c76fd3d9ab46b3c779cb3bd882ec1bdea0e9dbcf5b29d3d39d62bbe1959ec3d65a2613d9a4d91bed95182bd3c5ae9bdcc69e33d"
            "f166a1beca441e3d70ecb9bd61e3c13e89048d3df681a3beec3db83c57e8cd3c7bd51fbef3de54bc44a27ebd8a7b943c431e49bc67385bbe"
            "c64f4b3eae0886be6c7a14bde662f3bcf6baeb3ddba845bd36ec9ebe06948a3deb8b8fbe057e9abe53044d3e7c90c5bd7c9be5bda21c1d3e"
            "2b1963bda468183ec2d1673d88095a3debd407beda71023eae725d3dc405ad3c84bfb73c04c8acbd3d9ccc3d234a273da6637fbeb090cc3d"
            "34bf433dedd0f03d80393dbeb444353e089c92bc57f31ebeee8e203d48e315bd132a113ef820f53d1163083d84e77dbdf0d521be16c9b03d"
            "a55f6d3df5bd043e71f070bcb6be293c05e127bd7a4286bcbd9187bd959f37be6f50a1be910be3bed7ae90bd3a54c23bd7bce4bd8cdd44bc"
            "b8d5973dfc9384b942a277be7cc218bebaa98c3d14c165be451aaabd065acbbe917fa2bd8eb05fbd4d6fe7bef3f8adbe70bf98bd8c64aaba"
            "f0cfb3bccc1b18bd7995b2bc2ecbd53c192d82be56ad0dbdedd716beed3b103da202cf3d8fdec8bc1e2b78bdd44d8c3c5c17bbbe2b2462be"
            "b923d13d80d0cbbe3b7383bef74a7dbd8d6f483d781a243cd579d43c0dde223ec3c0fdbdad41313c49617a3d4bcb113e8467b7bed6580bbe"
            "75ba8dbef6acc63d3d19ad3c5f31543d1faa91bedc26af3da387773d4632ec3da98d913d709c8dbe04078e3d1e0adaba8a5d0ebe4381df3d"
            "64a027be0397173d48b6a9bd0e3ef63c4fff9d3e006b0cbe964b0b3ea7aee3bca6a94c3c3239f03d4376b4bdd65bdabef5eff3bde075c8bd"
            "a6a5793e0cb64d3d2b7428be8757be3e3e5102be08d138bef0ddfd3cb9b10dbe0079e1beb9a761be2c0858be9b051fbd85bac43d53e3a53c"
            "14d95b3ee98722bddd193fbe0d8e10be871366bc6120af3cde3aa6be824b61beef7aaebbe70644be958163be595b13bce31f1d3cbeb0bc3e"
            "6473903ea7411a3db8821abe4a9103bff4705d3ca4a8a7bd74ec24be8fc464beb9a6e1be9818393a82833bbea182933e782b3c3d5c8341be"
            "a7ff87bc0426a2beb7f846bdfc9b5bbe90acdd3c1eb7803e892d55be25eca4be87ee20bed91a2ebe2613e1bd460410be22c3f23d478c0dbe"
            "c23998be00bf4fbe3b00003d3641fdbdb0375fbedd39e33d983d56be7baafb3b58df2c3d10ae62bce9533fbb3158243dbe8048bebfb1573d"
            "019a17bef703e23c7d19c3bc121d87bd92f9853c3f9da13c2880693ea7b7b63da23e9e3c8fd8643d94379fbbe8925fbeeed712be06f442be"
            "7e521ebd9320e4bd6a7980bd92f840bef3de1c3db8e00e3ee2d528be11459c3b2da9c9bd08cb2bbeab3d7f3c88853cbe07d361be4cf7393d"
            "f57d5fbceb837a3d2b0bc8bde691293ea3d185be6ab1d7bcdab1d23d349822beced3423e777cfd3d47a420be7a8ecdbd4d9e4dbe659a10be"
            "638d9cbef87fefbecc4cdbbdebd7293e5665f73ac3f18b3d639cd1bc1270873dbaed543a65a232be335af63d8c91d8bee0b60cbeb4a2163c"
            "99db4cbea1a7683d1cee68bdc5059a3ee33a03bd3a9da3bd5f15efbd02956bbd2404003e27c9973c9f34723e8d6c48befe39da3c586d97be"
            "d016f03d294e8a3ef97d32bee04d9bbca7028f3da5eb59bef46d6a3cd0d107be20eb24bef0a4ecbec72f6fbe190e5bbe583e21bede638fbd"
            "83b1a03d15ec49be2f8c7fbefcd774beead7213e34cbf8bddd1e51bd9cb90bbf523043bd039c53bd6282febec63e68be5cd51cbe6b9e783e"
            "e66f03be4230203fea4d07be38720bbe03d7203dafe029beccd10cbe792d1ebe683cd6bed92363be7bae6fbed5e81e3ef8b5d7bde4a14abd"
            "5e72d03d154027bdcccb0fbd8465bbbec8a52a3f6bbb98bd1bd97cbe710380be560358be58314ebe40cc1abe4318adbdfc91ccbd514665bd"
            "dcb02e3e58c5ec3d57cb7cbe176742bdcc2d383ef8a23bbe29d2533d278739be370eecbe01337bbdb9537abeea349e3c6325963ce50941be"
            "34a9413edd2668be4ce91ebe801078be0138053cf472593dcb276cbe79203dbe367789bde7b420be8bea2cbef5345bba3ce0a93d111dbbbd"
            "d02d6d3df4990a3ea1ce85be684242beb1b6953d470f7cbe172df4bde71f31be105d99be6ae882bdb5ec96bea1b2d13dc2889e3b97fc5cbe"
            "61ad863d20e935be2a9646bcead272be5f07633e583d163e6eb681be8b0496be23e7f0bd884c7ebeb366ccbd35191bbe39ba4abd95eba73d"
            "b5f72dbc16df443eee8029be824c04be0c5a523e4f66c7bd52110dbdc8eb9abe00f59ebee7ca783dca22a6befbbe8d3e04ca123e0ff96dbe"
            "ea72bd3d7d4972be02000bbe0d92efbee55f4a3e977afd3d817ed4bdac3038be036162beb85a32be47ce45be8a7090bdbed3873d88e34dbe"
            "29de27bed2a126be756b97bd17faef3deac684be9d2f5e3b4862693d323b663deae052bda06368bc79e2c43de0d010beac78c33d91211bbd"
            "b08ba9398dc0a0bc1d135b3b3970003e1715283eafbf62bdb6f1b73d9e0a13be261c4c3de83c923df0d6683dcec347be63ded23bfbf181be"
            "fe8baf3d85a18f3c2984823ce71ab2bd388f31bdf90bdc3d5cd513be99e937bdf1e01ebeab3cc5beb8e0d73dc574193ef6e42a3d635b103e"
            "a89d70bef26a743ef4576abd0b15b13db1840a3e875a3abe059fc23dc5abcebeaae5ce3c2234dd3bdea1cebd1ed1d3be486ad63d37a05e3d"
            "ff7f9a3dd358773e8bb5883d5abe1bbe3e1d98bc3691133d465c22be627f263d53f180bc13cb913bfb6dc33ca8987b3d8bd0cb3dd9b2d53d"
            "5ed5833c9ffb163e33163fbec3d049bdd28f563ec492cf3cb34b203e667446be11b8893dd9b1903dcf7b43bea19417be86119ebda4c4d1bd"
            "1f7b53bdaaa7573e59bd56be183067bed319653d5d8f53bddfe68b3cf139d73df193793da4ae80bd523e85bdacb8ef3d9a381cbe288dcebd"
            "db33083e3fd5cfbd389bbbbd55ac00be9fbfc93d0b6c943cbfbfa63d0758143e5483f3bd61aecebd8a6dc33d298d663d3432dabd8a8e5c3e"
            "677e49be7c677fbec76842bc72d73d3db1b2d3bdbc133b3d388f78bd2380b63d4467093e92a6a13eb8e1533d43bb0c3e6833963ef28aafbd"
            "253b86bc9ff711be4769a33da739893da90253be5f373c3e741ced3d9bd98d3e9f7cfe3cb2aced3d7cd8683dc7ad1d3d161c0dbeccfe85be"
            "0213b13d7a8f85bd3991e3bc99acd1be5e0a09beb6f6d23d9c1590be3e8f59bc18f5f5bd29cea2bd3909033ee08314bfae528dbecb7d27bc"
            "19db0cbe45c526bda5a87dbea83e5b3e0058ccbe99c048bec90ab83d953156be27f95c3dbd41ae3d35fb19be4cc0f23bf9c228bebe5911be"
            "c34983bdcc12453d5d153c3da3927c3d40a484be4d03df3ce25760be520a333c647eebbc8b7ea4bd10596b3d9177b8be59e1a63c31ed2cbc"
            "6675173ddba5263d11ff0dbe9ed6f4bca17845bcd2c405be3045b53d37d8373d4a55093d69cbc83d843f9e3dbdf8c9bd74751a3dee575b3e"
            "406e343ee8c68e3e1dfababd692caf3d17dfad3cf9a651be68ca8d3d6d22c7bdab73a6bd1c48543d799c14be3b2301bed547273e2f51c9bd"
            "3109293eee710abee067ff3dfde664be97414f3eb6b0553d49694fbe6bf08fbebf049dbd7ed9bebdedd3c7be9362923c66565d3d64e4cc3e"
            "df13023e95664b3e083b53bea2c898bed78d8f3d76967ebe0522b7bdbf33cdbd3b418cbea697debcc93e74be60a7873eceb2333d93bd39be"
            "4562c43de229a5be4b3111bd614b70be0b96323e44ea573ef4d520be3e3e34becd2368be016692beffb9fdbd4eb211bec694583d77e500be"
            "8b27113e137e143e8b663e3d230fa3be0eee91be20508b3b96018dbec8bae73c3f20ba3c6e495cbd4971b33de7646e3e7382af3d12303c3c"
            "431dc4bde86e313db2252bbe7b50ddbb98d0383db614df3ba8e70c3ed00515bdd2ebb3bd280409bce40d3f3cb9c447be9e4d60bdf676bdbd"
            "4e2d57be1cfcb2be6052963d41bdb7bd47dd88bdcd76743d31c08cbd4583a63d6a164f3db0fc043d0b87453da04611bdce775cbdd729f03d"
            "bb664fbe74b0ee3da47441bbafe5873de25f21becc88cb3dc1dc153e503d003db065083eabc6d93da63a66bd1baa7fbedf642fbd101136be"
            "f52370bdc8ed53be90f056bdcae8023e6476a4bc641e043c4d6a873aaf3dca3dd03c50bdba628fbec713ad3be30ecfbed84c56befb95033d"
            "010626bd7092a9bdb0f129be96d94a3ed7de7bbe4bcd93bdd445383d3d3781beec48f8b9982074bd3dd749bd93723fbd06e74dbe42157fbe"
            "d986f5bcb122a4be31c5ee3d8b7e293e09fe9b3ced12033dec65023c9a29b1bc0a11a23d6a9603be794b103e209f0e3ec890213ea0e5803d"
            "4bcd773d95abda3c3c665cbd2b390d3e07bed73d02d989bc6840d23de77df9bd630b213d1ebefb3dd9c5b2bd8bc943bec97429bd1ef87ebc"
            "8211e7be10bb4dbe62861cbd2bd5a73e48b8513d2e4fe33cb00c303ef957963df36294bdd9134cbebda1bf3d9d7cf4bee8a882bee787f6bd"
            "b3c880bd2e393fbecbf6a73d4fbb7d3e27674fbe4c28a3be846acebd36a70fbdc12248bdf57a77bc43b8813ec0073f3e0f4dd0bdcf3ab5bc"
            "8e3eea3b59b34a3db5af83be791c43be1e543f3e2c6d0bbe0e8484bea43fedbd71cd09bfe3e36ebd3cdbacbe7861a93eb0db203c108853be"
            "76752f3e66b230bed55569bd063feebe27eec53ebca0a13d89ab8cbe786da6bd9d019dbec9f93dbe89fa1a3e89f51d3ec341523d55d495be"
            "f4cf043e402ebe3d63373bbe81a4403e1e21dc3d2a8515beba31e6bb451234be4b86fabe32d6a43b07ec12be9b370fbecab09dba77e225be"
            "312a163e79a57bbe4ad5dfbd64e51fbeb60c2dbc2e62aa3de1056cbe80bfd8bedf5052be23943abec9e9bebe08909dbe2b7441bd1b6088bd"
            "381a8bbe0f8d8abd1f0c673dd268a23c2af3f5bd77ebe93d99ca45bdd4f2a73d8d57a1bd0d19a2bec7d7953db5edd73cfd961b3ef5330bbd"
            "dcee13be8b93c1bd900214bec5c6043e59b482bc4982c8bd1a8158bdf9d553bd15d9393cfd81603d6c318a3d89f428be2f18aebd731a84be"
            "f2a5e2be43ef0ebedd1a9a3dc64fea3d728184be19febebd215bb53cf339763d79cf223d192531bee2c1fc3d9c2c7dbecbfcb1bdc67b013c"
            "06689cbde822acbdddede8bc096e753e0949e2bd80609ebd8d4396bd28f5b0bca9b7c5bd5e94e0bd4e1a0f3e80ac23bd01e488bebe8de439"
            "9babc93daa6f7e3e83b69bbe6db5003d2a18813dda8f5cbe07896b3cbc4051be8c30eebe64d49ebe438fb7bed73fa83cc0128d3dcd3519bd"
            "4f97693ea85c08be8a670a3e7366a1bee94b603e81bc9bbdad2942bed4b950beaddab0bcadaf37be659619be603a853de32cb83e48b1d23d"
            "a499f8bd69f4b9bea177563d12ac90be1c0fd6bbec42cc3da75c9bbed08bed3d03422a3e6aeda43d7c9cbd3d7d378fbe13b118be1d65ebbd"
            "9976e9bd8692ddbd9d4697bc58a0873de35717bf56b219be907f8d3d73098e3ec27dfcbb8646063ec1a88c3c724ba83d9d5b51be6717dcbd"
            "447400be7b99a1be7b4037bd5834263e87ffd9bd31189b3c4f7137bde681973d4d45dc3d5ecc1f3e12a3043d4b05ee3d6521af3ed33460bd"
            "92ecabbd3869dabcef3ec83cfae6d3bcde3582be80f6493e3a17113e5658a43dcd653c3d1077e43da748a4bd66b821be1c3d3cbd325566be"
            "49c97abe0857f33c48baccbd8d65a53dc27f30bdb0b0083ea58fcc3d5cce51bd30c00abed7bc8abe28cb7e3e151dedbe7d7f12bf85ebce3b"
            "f0b3e5bddac1003e30171d3c3304d53e8782a9bd3b8f8fbe4a0908be1bcc3cbe2cb30a3efcafab3dd214e5bc10e4abbe37af5fbe4792933d"
            "fda8e4bd639523be4813acbeca0f853ed243ec3a5423a4bd1342dcbdcd38843d3f01c8befd4cfb3dc26eb2bd0968093e612a413e11b684be"
            "1598043d82098cbe69ed0fbde165273c0269033e1fa6683d599f98bec068cfba434b5ebef3ab97beb375a6bc056f64be4f063cbd20b099bd"
            "86c587be1f79973dd22a65bc6d18bfbde1df43bdbd1ad53c169cd5bdd6829d3d34eefb3d442814be6051cc3cf23718be2536a7be65d1b33a"
            "ee846f3c580138bc2b6783bdfad8eb3d359cb4bc9d91c6bd1dfbb4bd70048fbe6135023e897de13d94cc7fbe0e8ae1bd81b251be5e42b8bc"
            "7dd4bc3d146239be737e883d9f1a83bdf018a6bd6a9d5f3d7d82d7bc8e8c79bc1751d23d8cd641beb85dbe3dba15e7bd5bf706be4462b03c"
            "267b69be806922bdd49952bc279cc43d50f00ebede46e1bda143553e7a233ebd12fb5d3d7b8e0f3e0ea3edbc46bebebe523539bdf19b8fbe"
        ),
        "<f4",
    ).reshape((64, 28)),
    np.frombuffer(
        bytes.fromhex(
            "b07448bd614a1d3db5aa8e3d96a30e3e028846be9769933daf30f33d08d6813e78b7483e777c253d3a4b983e5f6a25bdcb9bebbd5d25873e"
            "fe7847bdf3e3673e4604ccbd33424b3e653286bcbc0942be31b5033e11851d3e18f6233e3824213ef858bc3a9a2918be4381f5bd757a323e"
        ),
        "<f4",
    ).reshape((28,)),
    np.frombuffer(
        bytes.fromhex(
            "98b68c3eea04263ef913653efba0b33d97c8cc3db9f01c3ea43f2c3e1c66103ef602183e1329c03e286e91bd1aa8d23ec6faacbd32f3fe3d"
            "cb85d83db25dc33deecac03d3d8c233ee8ca17becd3fb9bd40c375bc34512f3dae8d83bda0a5043da53b6d3dd830a73badfa2abcd349fa3e"
            "e042ad3e9f72a3beda4fa7be3c12943cd0b7883cca91a5bb65969b3b439cbd3c489d153ee67c2f3e9a8bae3e348cd73e1fa7d8bdf4d9d6bd"
            "4f79953c2b11e53d584d13bef7f0a4bdaf8648bd7ee711beaf8b15bef8f99cbb822790bcb487f6bc03eb593c45de093d932ae53eb69b233f"
            "ec94cb3d8ae810bee3caed3db9e6b43d5ccbc03d06667f3d1b31c7bd1b4d0cbd678086bdf9c67cbe6aefe4bd980362bda401aebdf2edb3bd"
            "281b86bde7e99fbcfa5ad0beaa06f73c6ea403bf2a05813ee1a32f3b7649653bcdc3a93a37d34d3c1978863bb8f5ba3968399f3e92b0823e"
            "2f8fe23ed2aa94bd1dc784bd926740bd94e881bd37af49bd497e86be3603253b379190befec25ebe4a277cbce3bf8c3d972c00bea51389bd"
            "241705bcff333b3ef2a30c3e39ce013f10a0c33efc7d393cd3d6fd3a58f826bace38153cc4195d3c4d5daf3e1bbbbe3e82c0833edff6ae3e"
            "043c433c8bba9fbc1ec97c3ca32a4fbcd8a6213de54cfa3cb84e67be308120be60ca7bbe1f1ef03d3b12573c448260bd25e2b03c3062793d"
            "9206123efbcabf3e706231bd6e11053ede21853de262c33d63b5e53d84bd1c3e3b68333edf7b4fbc5ec298bedd4024bda9a2abbe2bc95fbc"
            "f239c9bcbcf2923df250003d6cad8abc06c8163e1efc6b3e2badbe3ee68d503e7a96133d11461d3d1ee9f83dc380bf3d1375913ee2b2fcbd"
            "4b68bf3dd6bff9bec7f6a8bed865553b01df55bd5971873d1d5ec13c0a1490bb396ff43e44a1453db259073f18b04cbe897af13b371a043c"
            "cba54e3ca7178e3d2cde9e3da8f0313e8d827f3ebc26873e5616993ed880c0bd756dcc3aa3d2c7bd7510cdbc711944bebb6580beb1d261be"
            "16434fbe7a0b903de2f7fabc5cf5f13c9932e23c70dc3a3c50d6eabb5be12bbd5897d03e13795bbef657443eade4dfbd272f1ebe62641bbe"
            "466f15be0e7a35beebc3533c98103fbe0f7ea9be217274be83b2c7bdfb07ef3df89499bcd9d727bda0065ebd245a39be56dc3ebde0499bbd"
            "a8a570be7dddd03d82a8aebd469f1c3d8370223df33f003da50f2e3db53ec03e08a48ebe0b35903d09cf48be3f7828be8dba2abeadae45be"
            "05566b3c886429bc65b7c13e8628c83eedebd33e89a15bbebdaf44bee17238be7800aebe1d4c41bee6d0223e9ab05d3ebc39923e2a6bbb3e"
            "d35dfa3dab09143e6f87d7ba1a71d03d77b3bf3b82d8973ef88b12be5a327abe59f9e3be645d263ec7d3353e21eb3e3e7e6a333eb5ce68bd"
        ),
        "<f4",
    ).reshape((28, 9)),
    np.frombuffer(
        bytes.fromhex("0379843c20bd2dbe6ac0b3bb1b5d45be5d519c3c6ebf2bbe08a904be617e1cbd37a0fc3d"),
        "<f4",
    ).reshape((9,)),
]


def quote_scores(patches):
    a, b, c, d, e, f, g, h = QUOTE_WEIGHTS
    z = np.clip((patches - QUOTE_MU) / QUOTE_SD, -6, 6)
    u = z.copy()
    u[..., :19] *= -1
    v = np.concatenate((z, u)) @ a + b
    v = (v * sigmoid(v)).reshape(len(v), -1) @ c + d
    v = (v * sigmoid(v)) @ e + f
    v = (v * sigmoid(v)) @ g + h
    out, other = np.split(v, 2)
    raw = (out[:, :2] + other[:, [1, 0]]) * 0.5
    odds = np.exp(np.clip(raw, -30, 30))
    probability = odds / (1 + odds.sum(-1, keepdims=True))
    return np.column_stack((out[:, 4:7] * 65, probability))


def liquidity_step(groups, x, state):
    # Храним 25 предыдущих срезов. Для прогноза доступны только события до текущего шага.
    current = depth_row(groups, state["scales"])
    before = np.frombuffer(bytes.fromhex(state.get("history", "")), "<f2").reshape(
        -1, *current.shape
    )
    rows = np.concatenate((before, current[None]))
    state["history"] = rows[-25:].tobytes().hex()
    sums = np.cumsum(rows[::-1], axis=0, dtype=np.float64)
    totals = sums[np.minimum(len(rows), LENSES) - 1].transpose(1, 0, 2)
    features = depth_features(totals, x[:, 28:29])
    return quote_scores(features)


def forecast(obs, state):
    groups = public_orders(obs, state["index"])
    x = np.asarray(event_row(groups, state["scales"]), dtype="<f4")
    base = apply_models(obs, state, x, flow_step(x, state))
    extra = liquidity_step(groups, x, state)
    return [v + u for v, u in zip(base, extra.tolist())]


def init(meta):
    info = meta["instruments"]
    symbols = sorted(info)
    return dict(
        end=meta["duration_s"],
        symbols=symbols,
        index={s: i for i, s in enumerate(symbols)},
        scales=[[*SCALES[info[s]["liquidity"]], info[s]["tick_size_kopecks"]] for s in symbols],
        ticks={s: info[s]["tick_size_kopecks"] for s in symbols},
        sectors={s: info[s]["sector"] for s in symbols},
        liq={s: info[s]["liquidity"] for s in symbols},
        prices={s: info[s]["open_ticks"] * info[s]["tick_size_kopecks"] for s in symbols},
        last=-1,
        lag=[[] for d in DILATIONS],
        plans={},
        block={},
        cost={},
        previous={},
        active={},
    )


def observe(obs, state):
    # Собственные покупки не должны подтверждать сигнал спроса.
    p = obs["portfolio"]["positions"]
    own = set()
    for r in obs["reports"]:
        if r["event_type"] != "OWN_FILL":
            continue
        if "trade_id" in r:
            own.add(r["trade_id"])
        s, q = r["symbol"], r["qty_lots"]
        n, c = state["cost"].get(s, [0, 0])
        if r["side"] == "BUY":
            n += q
            c += q * r["price_kopecks"] + r["fee_kopecks"]
        else:
            c = c * max(0, n - q) / n if n else 0
            n = max(0, n - q)
        state["cost"][s] = [n, c]
    for s in list(state["cost"]):
        if not p[s]:
            del state["cost"][s]
    for s in list(state["plans"]):
        if not p[s] and not obs["pending"]:
            if state["plans"][s].get("closing"):
                state["block"][s] = max(state["block"].get(s, 0), obs["step"] + 3)
            del state["plans"][s]
    flow = {}
    for tr in obs["trades"]:
        if tr.get("trade_id") not in own:
            s = tr["symbol"]
            flow[s] = flow.get(s, 0) + (
                tr["qty_lots"] if tr["aggressor_side"] == "BUY" else -tr["qty_lots"]
            )
    return flow


def other_signals(obs, state, flow):
    t = obs["step"]
    active = state["active"]
    for s in list(active):
        if active[s][0] <= t:
            del active[s]
    for msg in obs["news"]:
        rating = surprise(msg["text"])
        for s in state["symbols"]:
            if not rating or (
                s not in msg["mentioned_symbols"]
                and state["sectors"][s] not in msg["mentioned_sectors"]
            ):
                continue
            if rating < 0:
                state["block"][s] = t + 16
                active.pop(s, None)
                if s in state["plans"]:
                    state["plans"][s]["closing"] = True
                continue
            state["block"][s] = t
            asks = obs["books"][s]["asks"]
            a = asks[0][0] if asks else state["previous"].get(s, [0, 0])[1]
            if a:
                gain = 73.67 + 2.795 * (rating - 14) - 17.02 * bool(msg["mentioned_sectors"])
                active[s] = [t + 9, a, gain, "news"]
    for s, book in obs["books"].items():
        b, a = book["bids"], book["asks"]
        f = flow.get(s, 0)
        old = state["previous"].get(s, [0, 0, 0])
        state["previous"][s] = [b[0][0] if b else 0, a[0][0] if a else 0, f]
        if b and a:
            state["prices"][s] = (b[0][0] + a[0][0]) * 0.5 * state["ticks"][s]
        if s in active or state["block"].get(s, 0) > t or not anomaly(b, a, f, old[2]):
            continue
        v = book_features(b, a, f, old)
        score = expected_book_return(v)
        if f >= 50 and v[2] >= 25:
            score = max(score, 0.6 * v[2])
        if score >= 20:
            active[s] = [t + 5, a[0][0], score + 12, "book"]


def decide(obs, state, pred, flow):
    t = obs["step"]
    left = state["end"] - t
    if left < 2 or obs["pending"] or obs["open_orders"]:
        return {"type": "NOOP"}
    p = obs["portfolio"]
    cash = p["free_cash_kopecks"]
    held = p["positions"]
    marked = {s: n * state["prices"][s] for s, n in held.items() if n}
    gross = sum(marked.values())
    nav = cash + gross
    entry, exit_order = None, None
    for s, vector in zip(state["symbols"], pred):
        book, tick = obs["books"][s], state["ticks"][s]
        b, a = book["bids"], book["asks"]
        low, high = obs["price_bands"][s]
        sig = state["active"].get(s)
        pl = state["plans"].get(s)
        n = held[s]
        liq = state["liq"][s]
        move, delayed, trend, soon, immediate, up, down = vector[:7]
        direction, hold, short_hold, buy, short_buy, long_buy, rise, fall = vector[7:15]
        alternative, cash_gain, long_gain, higher, lower = vector[15:]
        gap = abs(cash_gain - buy)
        fall = (1 - WEIGHT) * fall + WEIGHT * lower
        hold = (1 - WEIGHT) * hold + WEIGHT * alternative
        buy = (1 - WEIGHT) * buy + WEIGHT * cash_gain
        long_buy = (1 - WEIGHT) * long_buy + WEIGHT * long_gain
        down = (1 - MIX) * down + MIX * fall
        gross_bp = 0.3 * move + 0.45 * delayed + 0.25 * trend
        # Разница выручек «остаться в бумаге» и «продать сейчас».
        hold_value = (1 - MIX) * gross_bp + MIX * hold
        if n:
            if not pl:
                pl = dict(start=t, origin="other", closing=True, anchor=0, edge=0)
                state["plans"][s] = pl
            num, cost = state["cost"].get(s, [0, 0])
            basis = cost / num if num else max(1, pl["anchor"] * tick)
            age = t - pl["start"]
            bp = 10000 * (b[0][0] * tick / basis - 1) - 5 if b else 0.0
            if sig and pl["origin"] == "flow" and not pl.get("closing") and bp < 20:
                pl.update(origin=sig[3], anchor=sig[1], start=t, edge=sig[2])
                age = 0
            if pl["origin"] == "flow":
                pl["weak"] = pl.get("weak", 0) + 1 if hold_value < REMAIN else 0
                done = (
                    age >= HOLD
                    or bp >= TAKE
                    or bp <= -STOP
                    or hold_value < -12
                    or (pl["weak"] >= GRACE and age >= 4)
                )
            else:
                done = age >= 20 or bp >= 78 or bp <= -45
            if done or left <= 16 or pl.get("closing"):
                pl["closing"] = True
                free = p["free_positions"][s]
                if free and b:
                    qty = min(10, free)
                    limit = min(high, max(low, b[0][0] * 9988 // 10000))
                    urgency = 1000 if left <= 16 or bp <= -30 or hold_value < -10 else 1
                    score = urgency + min(200, n * tick * b[0][0] / 100000)
                    if exit_order is None or score > exit_order[0]:
                        exit_order = (score, place(s, "SELL", qty, limit))
                continue
        if left <= 25 or t < 6 or not b or not a or state["block"].get(s, 0) > t:
            continue
        if not n and len(marked) >= SLOTS:
            continue
        ask, bid = a[0][0], b[0][0]
        spread = 10000 * (ask - bid) / ask
        if spread > 20:
            continue
        penalty = {"H": 1.0, "M": 3.0, "L": 9.0}[liq] + 0.5 * spread
        if sig:
            _, anchor, alpha, source = sig
            if ask * 10000 < anchor * 9980:
                continue
            edge = alpha - 10 - penalty - max(0.0, 10000 * (ask - anchor) / anchor)
            if edge < 6:
                continue
            limit = min(high, anchor * (10025 if source == "news" else 10012) // 10000)
        else:
            if pl and (pl["origin"] != "flow" or t - pl["start"] >= WINDOW):
                continue
            if not pl and t < 12:
                continue
            # Сети оценивают чистую прибыль с учётом исполнения.
            edge = (1 - MIX) * (gross_bp - 10 - penalty) + MIX * (0.75 * buy + 0.25 * long_buy)
            edge += MIN_H if liq == "H" else (-MIN_L if liq == "L" else 0)
            edge -= SAFETY * max(0.0, down - 0.12)
            # Небольшой объём позволяет раньше начать вход при расхождении оценок.
            if not pl:
                edge += 0.1 * min(30.0, gap)
            if edge < (ADD if pl else START) or down > MAX_DOWN:
                continue
            if pl and not pl["anchor"] * 9978 <= ask * 10000 <= pl["anchor"] * 10016:
                continue
            source, anchor = "flow", ask
            limit = min(high, ask * 10010 // 10000)
        if limit < max(low, ask):
            continue
        unit = limit * tick
        unit += (unit + 1999) // 2000
        cap = min(CAP, {"H": 1.0, "M": 1.0, "L": 0.50}[liq])
        # Ограничиваем сумму новой покупки при слабом прогнозе.
        if source == "flow":
            cap = min(cap, 0.32 + 0.67 * max(0.0, edge) / CONFIRM)
        room = min(cash, nav * cap - max(n * unit, marked.get(s, 0)), nav * 0.995 - gross)
        max_n = {"H": MAX_H, "M": MAX_M, "L": MAX_L}[liq]
        qty = min(10, max_n - n - p["pending_buys"][s], int(room // unit))
        if source == "flow" and not pl and (edge < 7 or gap > 22):
            qty = min(qty, 5)
        if qty <= 0:
            continue
        depth = sum(q for price, q in a if price <= limit)
        score = min(qty, max(3, depth)) * unit * edge
        if entry is None or score > entry[0]:
            entry = (score, place(s, "BUY", qty, limit), source, anchor, edge)
    if exit_order and (
        not entry or exit_order[0] >= 1000 or entry[0] * SWAP < exit_order[0] * 100000
    ):
        return exit_order[1]
    if entry:
        _, cmd, source, anchor, edge = entry
        s = cmd["symbol"]
        if s not in state["plans"]:
            state["plans"][s] = dict(start=t, origin=source, anchor=anchor, edge=edge)
        return cmd
    return {"type": "NOOP"}


def act(obs, state):
    t = obs["step"]
    if state["last"] + 1 != t:
        state["lag"] = [[] for d in DILATIONS]
        state["hidden"] = ""
        state["ring"] = ""
        state["history"] = ""
    state["last"] = t
    flow = observe(obs, state)
    other_signals(obs, state, flow)
    pred = forecast(obs, state)
    return decide(obs, state, pred, flow), state
