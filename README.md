# gtv-verification

Численная верификация ключевых результатов корпуса «Гипотеза тактовой
Вселенной» (редакция С140-rev): спектр масс, матрица смешивания PMNS,
космологические параметры, решёточная динамика. Четыре автономных скрипта
на Python 3.10+, зависимость — только numpy.

## Состав пакета

| Скрипт | Что проверяет |
|---|---|
| `gtv_3d_lattice.py` | Радиальный профиль сжатия решётки вокруг керна, отклонение волнового пакета (скейлинг b/a = 3…12) |
| `gtv_fermion_orbits.py` | Полный перебор 99 фермионных циклов в 14-узловой ячейке ГЦК, классификация по 7 орбитам группы O_h |
| `gtv_spectrum_cosmo.py` | Спектр масс (лептоны, кварки, нейтрино, адроны), PMNS, космология (С129–С140) |
| `gtv_lattice_dynamics.py` | Решёточная динамика: дисперсия С75, досветовость, анизотропия v_гр (находка ×2 в С103), симплектика С125, массивные намотки С104 |
| `gtv_ane.py` | g−2 электрона: башня КЭД до 5 петель (АКНН-2019), бюджет цифр, арбитраж источников α (С141–С143) |
git add README.md gtv_ane.py
git commit -m "docs: add gtv_ane.py to package list; add QED tower script (S141-S143)"
git push
git add README.md gtv_ane.py G_T_V_5.6.5_S141_D20.docx reestr_izmeneniy_v3_S141_D20.md
git commit -m "release: corpus 5.6.5 — S141 via D20 door (S30<->S130, T7), registry v3"
git push




## Запуск

```bash
pip install numpy
python gtv_spectrum_cosmo.py
python gtv_lattice_dynamics.py
python gtv_ane.py
