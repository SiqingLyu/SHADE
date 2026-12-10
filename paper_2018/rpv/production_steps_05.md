# Production entry points 05

Run from the materialized tree with upstream input mounts configured, in this order. Use Shi_geometry_Jacobson2018 for the main technical and eight-city results.

```bash
python "national_common_grid/national_shadow_center5/common_time_domain/code/height_c.py"
python "national_common_grid/national_shadow_center5/common_time_domain/code/city_tilts.py"
python "national_common_grid/national_shadow_center5/common_time_domain/code/city_report.py"
python "national_common_grid/national_shadow_center5/common_time_domain/code/paper_tables.py" --full
```
