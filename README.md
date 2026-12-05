# gtv-verification

Численная верификация ключевых результатов корпуса «Гипотеза тактовой
Вселенной» (редакция 5.6.5): спектр масс, матрица смешивания PMNS,
космологические параметры, решёточная динамика, аномальный магнитный
момент электрона. Пять автономных скриптов на Python 3.10+,
зависимость — только numpy.

## Состав пакета

| Скрипт | Что проверяет |
|---|---|
| `gtv_3d_lattice.py` | Радиальный профиль сжатия решётки вокруг керна, отклонение волнового пакета (скейлинг b/a = 3…12) |
| `gtv_fermion_orbits.py` | Полный перебор 99 фермионных циклов в 14-узловой ячейке ГЦК, классификация по 7 орбитам группы O_h |
| `gtv_spectrum_cosmo.py` | Спектр масс (лептоны, кварки, нейтрино, адроны), PMNS, космология (С129–С140) |
| `gtv_lattice_dynamics.py` | Решёточная динамика: дисперсия С75, досветовость, анизотропия v_гр (находка ×2 в С103), симплектика С125, массивные намотки С104 |
| `gtv_ane.py` | g−2 электрона: башня КЭД до 5 петель (АКНН-2019), бюджет цифр, арбитраж источников α, механика двери D20 (С141–С143) |


git add gtv_ane.py README.md G_T_V_5.6.6_S134_epsilon.docx reestr_izmeneniy_v4_S134_epsilon.md
git commit -m "release: corpus 5.6.6 — S134 ansat 99.4% closed, epsilon two branches (T8), registry v4"
git push

git add gtv_ane.py
git commit -m "gtv_ane v1.4: T9 hop between hexagons — transit phase budget, motion quantum, split shares; fix v6 background formula"
git push


## Запуск

```bash
pip install numpy
python gtv_3d_lattice.py
python gtv_fermion_orbits.py
python gtv_spectrum_cosmo.py
python gtv_lattice_dynamics.py
python gtv_ane.py
