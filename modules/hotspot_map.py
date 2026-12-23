"""Offline-capable Leaflet layers. No coordinate remapping or clustering."""

from base64 import b64encode
from functools import lru_cache
from math import sqrt
import folium
from folium.plugins import HeatMap
from branca.element import Template
from .data_loader import ROOT, COLORS


@lru_cache
def asset(filename, mime):
    src = (ROOT / "assets" / filename).read_bytes()
    return f"data:{mime};base64," + b64encode(src).decode()


class Grid(folium.map.Layer):
    """Draw lat/lon lines on Leaflet tiles even in a room without Wi-Fi."""

    _template = Template("""
    {% macro script(this, kwargs) %}
    var {{this.get_name()}} = L.gridLayer({attribution:"Geographic grid", noWrap:true});
    {{this.get_name()}}.createTile=function(coords){
      const cv=document.createElement('canvas'), w=256;
      cv.width=cv.height=w;
      const g=cv.getContext('2d'), z=coords.z, map={{this._parent.get_name()}};
      const base=L.point(coords.x*w,coords.y*w),tl=map.unproject(base,z),br=map.unproject(base.add([w,w]),z);
      let step=Math.pow(10,Math.floor(Math.log10((br.lng-tl.lng)/2)));
      if((br.lng-tl.lng)/step>9)step*=5;
      else if((br.lng-tl.lng)/step>5)step*=2;
      g.fillStyle='#101C30';g.fillRect(0,0,w,w);g.lineWidth=1;g.font='11px Arial';g.fillStyle='#859BAE';g.strokeStyle='#24344A';
      const fmt=n=>n.toFixed(Math.max(0,-Math.floor(Math.log10(step))))+'°';
      for(let l=Math.ceil(tl.lng/step)*step;l<br.lng;l+=step){
         let x=map.project([0,l],z).x-base.x;g.beginPath();g.moveTo(x,0);g.lineTo(x,w);g.stroke();g.fillText(fmt(l),x+5,18);
      }
      for(let l=Math.ceil(br.lat/step)*step;l<tl.lat;l+=step){
         let y=map.project([l,0],z).y-base.y;g.beginPath();g.moveTo(0,y);g.lineTo(w,y);g.stroke();g.fillText(fmt(l),6,y-5);
      }
      return cv;
    };
    {% endmacro %}
    """)

    def __init__(self):
        super().__init__(name="Coordinate grid", overlay=False, control=True, show=True)
        self._name = "Grid"


def build_map(sites, focus=None, preview=False):
    latlon = sites[["centroid_lat", "centroid_lon"]].to_numpy().tolist()
    m = folium.Map(
        location=latlon[0], tiles=None, zoom_start=10, control_scale=not preview, zoom_snap=0.25, scroll_wheel_zoom=not preview
    )
    m.default_js = [("leaflet", asset("leaflet.min.js", "text/javascript"))]
    m.default_css = [("leaflet_css", asset("leaflet.css", "text/css"))]
    if preview:
        # Keep a coordinate reference visible even when map tiles are unavailable.
        Grid().add_to(m)
    else:
        grid = Grid()
        grid.show = False
        grid.add_to(m)
    folium.TileLayer("OpenStreetMap", name="Streets", show=True, max_zoom=19).add_to(m)
    m.get_root().header.add_child(folium.Element("""<style>
    img.leaflet-tile{filter:invert(1) hue-rotate(180deg) saturate(.55) brightness(1.2) contrast(.84)}
    .leaflet-container{background:#101C30;font-family:Arial,sans-serif}
    .leaflet-bar,.leaflet-control-layers{border:0!important;border-radius:8px!important;box-shadow:0 2px 8px #172b4930!important;overflow:hidden}
    .leaflet-bar a{color:#dcecff!important}
    .leaflet-tooltip{font-size:12px;border:0;padding:9px 12px;border-radius:7px;color:#122342}
    .leaflet-control-attribution{font-size:10px!important}
    .leaflet-bar a,.leaflet-control-layers,.leaflet-tooltip,.leaflet-control-attribution,.leaflet-control-scale-line{background:#101e32!important;color:#dae9ff!important;border-color:#324760!important}
    .leaflet-control-attribution a{color:#8cbeff!important}.leaflet-control-layers input{accent-color:#579cff}
    </style>"""))
    if not preview:
        heat = HeatMap(
            [
                [s.centroid_lat, s.centroid_lon, sqrt(s.selected_count / sites.selected_count.max())]
                for s in sites.itertuples()
            ],
            name="Record heatmap",
            radius=30,
            blur=22,
            max_zoom=10,
            min_opacity=0.2,
            show=False,
        )
        # Keep both scripts in order, loaded only from the bundled files.
        heat.default_js = []
        m.default_js.append(("leaflet_heat", asset("leaflet-heat.js", "text/javascript")))
        heat.add_to(m)
    group = folium.FeatureGroup(name="Hotspots").add_to(m)
    for s in sites.itertuples():
        chosen = focus == s.cluster_id
        if preview:
            folium.CircleMarker([s.centroid_lat, s.centroid_lon], radius=11,
                stroke=False, fill=True, fill_color=COLORS[s.hotspot_risk_class],
                fill_opacity=.17, interactive=False).add_to(group)
        folium.CircleMarker(
            [s.centroid_lat, s.centroid_lon],
            radius=10 if chosen else (5 if preview else 6.5),
            tooltip=f"Hotspot #{s.cluster_id} · {s.hotspot_risk_class} · {s.risk_aware_score:.5f} · {s.selected_count:,} records",
            color="#ffffff" if chosen else "#10203a",
            weight=3 if chosen else 1.6,
            fill=True,
            fill_color=COLORS[s.hotspot_risk_class],
            fill_opacity=0.92,
        ).add_to(group)
    if not preview:
        folium.LayerControl(collapsed=False).add_to(m)
    if focus is None:
        m.fit_bounds(latlon, padding=(18, 18) if preview else (40, 40), max_zoom=13)
    else:
        p = sites[sites.cluster_id.eq(focus)].iloc[0]
        m.fit_bounds([[p.centroid_lat, p.centroid_lon]] * 2, max_zoom=12)
    return m
