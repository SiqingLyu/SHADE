# Production entry points 01

Run from the materialized tree with upstream input mounts configured, in this order. Use Shi_geometry_Jacobson2018 for the main technical and eight-city results.

```bash
python "national_common_grid/national_aggregation/build_analysis_cells.py"
python "national_common_grid/national_aggregation/release_domain.py"
python "national_common_grid/national_shadow_center5/code/integrate.py"
python "national_common_grid/national_shadow_center5/common_time_domain/code/physical.py"
python "national_common_grid/national_shadow_center5/common_time_domain/code/national_hours.py"
python "national_common_grid/national_shadow_center5/common_time_domain/code/national_finish.py"
python "national_common_grid/national_shadow_center5/fig1_cell_area_fixed_window/code/data.py"
python "national_common_grid/national_shadow_center5/fig1_cell_area_fixed_window/code/ten_hours.py"
```
