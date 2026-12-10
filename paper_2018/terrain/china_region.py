"""Regional planning and pixel-centre output mask; never clips DEM occluders."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import box, shape
from shapely.strtree import STRtree
from rasterio.warp import transform as transform_xy


class Region:
    def __init__(self, path):
        path = Path(path)
        raw = path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        obj = json.loads(raw)
        features = obj.get('features', [dict(geometry=obj)])
        self.geoms = [shapely.make_valid(shape(f['geometry'])) for f in features]
        if not self.geoms or any(g.is_empty for g in self.geoms):
            raise ValueError('ROI must contain nonempty WGS84 polygons')
        if any(g.geom_type not in ('Polygon', 'MultiPolygon') for g in self.geoms):
            raise ValueError('ROI must contain Polygon/MultiPolygon geometries')
        self.tree = STRtree(self.geoms)
        bounds = np.array([g.bounds for g in self.geoms])
        self.bounds = (bounds[:, 0].min(), bounds[:, 1].min(),
                       bounds[:, 2].max(), bounds[:, 3].max())
        if not (-180 <= self.bounds[0] < self.bounds[2] <= 180 and
                -90 <= self.bounds[1] < self.bounds[3] <= 90):
            raise ValueError('ROI coordinates must be WGS84 degrees')

    @lru_cache(maxsize=4)
    def clipped(self, lon, lat):
        tile = box(lon, lat, lon + .5, lat + .5)
        pieces = [self.geoms[int(i)].intersection(tile)
                  for i in self.tree.query(tile, predicate='intersects')]
        return shapely.union_all([g for g in pieces if g.area > 0])

    def keys(self):
        x0, y0, x1, y1 = self.bounds
        for ix in range(math.floor(x0*2), math.ceil(x1*2)):
            for iy in range(math.floor(y0*2), math.ceil(y1*2)):
                key = (ix/2, iy/2)
                if not self.clipped(*key).is_empty:
                    yield key

    def mask(self, lon, lat, out_shape, transform, crs):
        geom = self.clipped(lon, lat)
        shapely.prepare(geom)
        height, width = out_shape
        result = np.zeros(out_shape, bool)
        columns = np.arange(width, dtype=float) + .5
        # Bounded coordinate arrays; includes boundary points, excludes outside centres.
        for start in range(0, height, 256):
            rows = np.arange(start, min(start+256, height), dtype=float) + .5
            cc, rr = np.meshgrid(columns, rows)
            xx = transform.c + transform.a*cc + transform.b*rr
            yy = transform.f + transform.d*cc + transform.e*rr
            if crs.to_epsg() != 4326:
                xx, yy = transform_xy(crs, 'EPSG:4326', xx.ravel(), yy.ravel())
                xx = np.asarray(xx).reshape(cc.shape)
                yy = np.asarray(yy).reshape(rr.shape)
            result[start:start+len(rows)] = shapely.intersects_xy(geom, xx, yy)
        return result


@lru_cache(maxsize=1)
def load_region(path):
    return Region(path)
