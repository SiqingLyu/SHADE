# Static rooftop factors for the 2018 national domain

Run from the repository root with Python 3.9 or later, NumPy, rasterio, pyproj, geopandas, shapely and a GDAL-compatible vector reader. Use the two archives in the companion Zenodo deposit, the tiled 2018 CBRA and EULUC 10 m inputs, and the original 2018 GUB China polygons. The public national height archive contains height in **metres**. The entry point checks its GeoTIFF unit tag and processes those values directly.

```sh
python paper_2018/rpv/static_factors.py \
  --domain "$DATA/roof_domain_inputs.zip" \
  --heights "$DATA/China_building_height_2018_10m.zip" \
  --cbra "$CBRA_2018" --euluc "$EULUC_10M" --gub "$GUB_2018_SHP" \
  --out "$RESULTS/static_factors" --workers 4
```

Supply an empty output directory. The program joins the original tile collections by the coordinates in their filenames. It classifies CBRA pixels coded 255. Outside GUB it assigns rural, and inside GUB it assigns urban residential for EULUC 101, industry for 301 and public for the remaining classes. It uses the WGS84 ellipsoidal areas of 10 m roof pixels to compute the original class shares and mean height. A zero on a selected roof pixel contributes zero height and retains its area in the height denominator. The common-domain roof in the deposit determines the numerator of the density used in the final BF. The denominator is the spherical area of the geographic analysis cell with radius 6,378,137 m. Those area conventions correspond to two different stages of the study.

Each 1 km GeoTIFF uses the submitted analysis grid; valid zeros within the domain are retained. There are four `BF_<type>`, four `DF_<type>`, four `FR_<type>`, one area-weighted `weighted_BF` and one `PF`. BF and DF use the published piecewise specifications in Shi et al. (2025), *Nature Cities* 2, 650–661, Extended Data Table 1. The main PF uses the Shi row-spacing geometry and the Jacobson tilt polynomial, with winter-solstice declination and a 45° solar hour angle. The alternate annual-energy-optimized tilt is documented separately in the archived RPV workflow. The domain checksums are verified on input.
