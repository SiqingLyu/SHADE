# Production entry points 02

Run from the materialized tree with upstream input mounts configured, in this order. Use Shi_geometry_Jacobson2018 for the main technical and eight-city results.

```bash
python "national_common_grid/national_shadow_center5/code/strata.py"
python "national_common_grid/national_shadow_center5/common_time_domain/code/national_finish.py"
python "national_common_grid/national_shadow_center5/common_time_domain/code/grid_tables.py"
python "national_common_grid/national_shadow_center5/common_time_domain/code/beijing_hourly.py"
```
