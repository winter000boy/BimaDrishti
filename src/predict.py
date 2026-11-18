"""Flood check for one farm: live Sentinel-1 radar from Microsoft Planetary Computer + the trained U-Net."""
import math

import numpy as np
import planetary_computer
import pystac_client
import rasterio
import torch
import torch.nn as nn
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom

STAC_URL      = 'https://planetarycomputer.microsoft.com/api/stac/v1'
RTC_TO_SIGMA0 = 0.8          # gamma0 -> sigma0 on flat terrain (cos of ~37 deg incidence), as in the notebook
PIXEL_M       = 10           # same pixel size as the training data
CONTEXT_M     = 1000         # radar is read this far around the farm so the model sees the surroundings
MAX_PX        = 1024         # ~10 km across; larger areas are too slow on a laptop CPU
MIN_COVER     = 0.9          # a scene must have radar data on 90% of the farm to be used


# Copied from the training notebook: the saved weights only load into the same layers.
class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch, base=32, depth=4, dropout=0.1):
        super().__init__()
        widths = [base * 2 ** i for i in range(depth + 1)]
        self.down, c = nn.ModuleList(), in_ch
        for w in widths:
            self.down.append(ConvBlock(c, w)); c = w
        self.pool, self.drop = nn.MaxPool2d(2), nn.Dropout2d(dropout)
        self.up, self.up_conv = nn.ModuleList(), nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.up.append(nn.ConvTranspose2d(c, w, 2, stride=2))
            self.up_conv.append(ConvBlock(2 * w, w)); c = w
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x)
            if i < len(self.down) - 1:
                skips.append(x); x = self.pool(x)
        x = self.drop(x)
        for up, conv, skip in zip(self.up, self.up_conv, reversed(skips)):
            x = conv(torch.cat([up(x), skip], dim=1))
        return self.head(x)                       # logits; sigmoid gives water probability


def load_model(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['channel_names'] != ['VV', 'VH']:
        raise ValueError(f'need the radar-only model (VV, VH); this file uses {ck["channel_names"]}')
    if not ck['s1_is_db']:
        raise ValueError('this model was trained before the band-order fix; use the new flood_unet_S1.pt from Kaggle')
    model = UNet(2, ck['base_channels'])
    model.load_state_dict(ck['state_dict'])
    return model.eval(), ck


def square_farm(lat, lon, half_m=100):
    """GeoJSON square of side 2 * half_m metres centred on lat, lon."""
    dlat, dlon = half_m / 111_320, half_m / (111_320 * math.cos(math.radians(lat)))
    return {'type': 'Polygon', 'coordinates': [[[lon - dlon, lat - dlat], [lon + dlon, lat - dlat], [lon + dlon, lat + dlat],
                                                [lon - dlon, lat + dlat], [lon - dlon, lat - dlat]]]}


def farm_grid(farm):
    """10 m grid in the farm's UTM zone covering the farm plus CONTEXT_M, the farm mask on it, and the farm area in ha."""
    if farm.get('type') != 'Polygon':
        raise ValueError('draw the farm as one polygon or rectangle')
    lon, lat = np.mean(farm['coordinates'][0], axis=0)
    crs = f'EPSG:{(32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1}'
    geom = transform_geom('EPSG:4326', crs, farm)
    xy = np.array(geom['coordinates'][0])
    x0, y0 = np.floor((xy.min(0) - CONTEXT_M) / PIXEL_M) * PIXEL_M
    x1, y1 = np.ceil((xy.max(0) + CONTEXT_M) / PIXEL_M) * PIXEL_M
    shape = (int(round((y1 - y0) / PIXEL_M)), int(round((x1 - x0) / PIXEL_M)))
    if max(shape) > MAX_PX:
        raise ValueError(f'the area is too large ({max(shape) * PIXEL_M / 1000:.0f} km across); draw a single farm')
    transform = from_origin(x0, y1, PIXEL_M, PIXEL_M)
    mask = rasterize([geom], out_shape=shape, transform=transform).astype(bool)
    if not mask.any():
        raise ValueError('the farm is smaller than one 10 m radar pixel')
    x, y = xy[:, 0], xy[:, 1]
    area_ha = abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2 / 1e4      # shoelace formula
    return crs, transform, shape, mask, float(area_ha)


def read_radar(item, crs, transform, shape):
    """VV and VH in dB on the farm grid, in the same units as the training data (NaN where the scene has no data)."""
    bands = []
    for pol in ('vv', 'vh'):
        with rasterio.open(item.assets[pol].href) as src, \
             WarpedVRT(src, crs=crs, transform=transform, width=shape[1], height=shape[0], resampling=Resampling.bilinear) as vrt:
            a = vrt.read(1).astype(np.float32)
        a[a <= 0] = np.nan
        bands.append(10 * np.log10(a * RTC_TO_SIGMA0))
    return np.stack(bands)


@torch.no_grad()
def water_probability(model, ck, raw):
    x = np.stack([(np.clip(raw[c], lo, hi) - mu) / sd for c, (lo, hi, mu, sd) in enumerate((ck['norm']['VV'], ck['norm']['VH']))])
    x[~np.isfinite(x)] = 0.0
    h, w = x.shape[1:]
    x = np.pad(x, ((0, 0), (0, (-h) % 16), (0, (-w) % 16)), mode='reflect')
    return torch.sigmoid(model(torch.from_numpy(x[None].astype(np.float32))))[0, 0, :h, :w].numpy()


def find_pair(bbox, pre_dates, post_dates, crs, transform, shape, mask):
    """First after-flood scene with a before-flood scene from the same orbit, both covering the farm."""
    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    search = lambda dates: sorted(catalog.search(collections=['sentinel-1-rtc'], bbox=bbox, datetime=dates).items(),
                                  key=lambda it: it.datetime)
    pre_items, post_items = search(pre_dates), search(post_dates)
    for post in post_items:
        same_orbit = [p for p in pre_items if p.properties.get('sat:relative_orbit') == post.properties.get('sat:relative_orbit')]
        if not same_orbit:
            continue
        raw_post = read_radar(post, crs, transform, shape)
        if np.isfinite(raw_post[0])[mask].mean() < MIN_COVER:
            continue
        for pre in reversed(same_orbit):                      # latest before-flood scene first
            raw_pre = read_radar(pre, crs, transform, shape)
            if np.isfinite(raw_pre[0])[mask].mean() >= MIN_COVER:
                return pre, post, raw_pre, raw_post
    raise RuntimeError(f'no before/after Sentinel-1 pair from the same orbit covers this farm '
                       f'({len(pre_items)} before, {len(post_items)} after scenes found); widen the date ranges')


def check_farm(model, ck, farm, pre_dates, post_dates):
    """Newly flooded share of the farm between the two periods (dates as 'YYYY-MM-DD/YYYY-MM-DD')."""
    crs, transform, shape, mask, area_ha = farm_grid(farm)
    lons, lats = zip(*farm['coordinates'][0])
    pre, post, raw_pre, raw_post = find_pair((min(lons), min(lats), max(lons), max(lats)), pre_dates, post_dates,
                                             crs, transform, shape, mask)
    water_pre = water_probability(model, ck, raw_pre) >= ck['threshold']
    p_post = water_probability(model, ck, raw_post)
    new_flood = (p_post >= ck['threshold']) & ~water_pre      # water that was already there (rivers, ponds) is not a loss
    valid = (np.isfinite(raw_pre[0]) & np.isfinite(raw_post[0]))[mask]
    return {'pre_date': pre.datetime, 'post_date': post.datetime, 'orbit': post.properties.get('sat:relative_orbit'),
            'area_ha': area_ha, 'valid_frac': float(valid.mean()),
            'satellite_pct': float(100 * new_flood[mask][valid].mean()) if valid.any() else 0.0,
            'vv_pre': raw_pre[0], 'vv_post': raw_post[0], 'p_post': p_post, 'water_pre': water_pre,
            'new_flood': new_flood, 'farm': mask}
