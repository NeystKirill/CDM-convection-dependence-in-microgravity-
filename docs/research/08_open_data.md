# Открытые данные

## Что скачано

Итоговый отчёт s‑Flame и 276 записей датчиков с файлами настроек, 715 МБ, в `data/psi23/`: 144 азотных и 132 гелиевых. Папка `data/` в git не попадает. Большой архив **не скачивался**. Разбор: [13](13_real_flames_check.md), таблица: [15](15_iss_atlas.md).

## Архив NASA PSI

[Physical Sciences Informatics](https://psi.nasa.gov/physci/repo/search?q=combustion&data_source=psi&data_type=investigation) — открытый архив, 26 записей по запросу «combustion», вход не нужен.

| Набор | Что внутри | Зачем нам |
|---|---|---|
| [PSI‑23, s‑Flame](https://psi.nasa.gov/physci/repo/data/investigations/PSI-23) | H2, CH4, C2H4 с азотом и гелием, 21 и 30 % O2 | **Главный.** Оба вида гашения и колебания |
| [PSI‑10, Flame Design](https://psi.nasa.gov/physci/repo/data/investigations/PSI-10) | Этилен, большие пламёна | Радиационное гашение |
| [PSI‑159, CFI‑G](https://psi.nasa.gov/physci/repo/data/investigations/PSI-159) | Холодные пламёна газов | Что остаётся после гашения |
| [PSI‑20, BRE](https://psi.nasa.gov/physci/repo/data/investigations/PSI-20) | Плоская горелка, имитация твёрдого топлива | Горение без потока |
| [PSI‑69, FLEX](https://psi.nasa.gov/physci/repo/data/investigations/PSI-69), [PSI‑68, FLEX‑2](https://psi.nasa.gov/physci/repo/data/investigations/PSI-68) | Капли | Проверка на другом топливе |
| [PSI‑26, BASS](https://psi.nasa.gov/physci/repo/data/investigations/PSI-26), [PSI‑25, BASS‑II](https://psi.nasa.gov/physci/repo/data/investigations/PSI-25) | Твёрдые материалы | Связь с настоящим пожаром |
| [PSI‑98](https://psi.nasa.gov/physci/repo/data/investigations/PSI-98), [99](https://psi.nasa.gov/physci/repo/data/investigations/PSI-99), [100](https://psi.nasa.gov/physci/repo/data/investigations/PSI-100), Saffire | Крупные пожары | Контекст |

## s‑Flame подробнее

- Лицензия CC0, DOI [10.60555/k57n-p030](https://doi.org/10.60555/k57n-p030). При использовании NASA просит указывать DOI.
- 18 дней опытов, сентябрь 2019 — июль 2020, 276 зажиганий.
- Страница показывает 728 ГБ. Почти всё это сырые изображения.

| Что нужно | Размер |
|---|---|
| Таблица опытов | 2 КБ |
| Итоговый отчёт (PDF) | 3,2 МБ |
| Запись датчиков одного пламени (CSV) | обычно 2,6 МБ |
| 20 пламён | около 50 МБ |
| Все 288 записей датчиков | 771 МБ |

В CSV 125 отсчётов в секунду: расходы, три фотоумножителя, термопары, шесть радиометров. Для колебаний на 1–5 Гц этого с запасом.

**Полный каталог** с именами и размерами всех файлов отдаётся одним запросом, 8 МБ:

```bash
curl -s https://psi.nasa.gov/geode-py/ws/repo/investigations/PSI-23 -o catalogue.json
```

Список лежит в поле `added`. Из него видно, что ещё есть на каждое пламя:

| Файл | Размер |
|---|---|
| Обычное видео `..._udp_TEST.mp4` | 20–45 МБ |
| Фактические условия, уставки расхода, комментарии операторов (`as run`, `TP`, `mfcSetpoints`, `Comments`) | килобайты |
| Научные камеры (`ACME`, `HiBMS`, `INTNS`, `LLL-UV`) | от 100 до 800 МБ каждая, **не нужны** |

Недостающие 12 записей датчиков: 19256B2_1, 19304A7, 19352D4, 19352D5, 19352D6, 20132A4, 20132B6, 20136K4, 20160A3, 20160B4, 20160H7, 20176K1_1. Они пока не скачаны, видео тоже.

## Другие источники

- Таблица 17 этиленовых пламён: [диссертация Waddell](https://api.drum.lib.umd.edu/server/api/core/bitstreams/5523b6f6-11fe-4493-9183-626127ec4e12/content), приложения с матрицами опытов: [Kim, 2022](https://api.drum.lib.umd.edu/server/api/core/bitstreams/278c77a3-6e86-4dc5-8413-c0381ebe74a9/content).
- [Список публикаций ACME](https://www1.grc.nasa.gov/wp-content/uploads/ACME-publications-20230830.pdf).
- [BLASTNet](https://arxiv.org/pdf/2207.12546v1.pdf): данные моделирования потоков для ML, к нашему пламени прямо не относятся.
