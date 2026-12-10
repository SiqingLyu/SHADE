"""Update Fig. 5 and SI Fig. 9 in a new copy of the Windows PowerPoint master."""
import ast
from hashlib import sha256
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree as E
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
PRIOR = PACKAGE.parent / "validation_recompute"
DATA = PRIOR / "02_urumqi_0.250/figure_source_data"
ART = PACKAGE / "replacement_figures"
QA = PACKAGE / "check_records"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "Edit_Revised_Figures_20261123"))
from edit_deck import NS, EMU, convert_svg, group, extent, el, xml, tree

TYPES = ["rural", "urban_residential", "industry", "public"]
STAGES = ["physical", "technical", "deployable", "net_revenue"]
CITIES = ["南京", "上海", "重庆", "北京", "沈阳市", "广州市", "乌鲁木齐市", "西安市"]
NAMES = ["Nanjing", "Shanghai", "Chongqing", "Beijing", "Shenyang", "Guangzhou", "Urumqi", "Xi'an"]
CLASSES = ["Rural residential", "Urban residential", "Industrial", "Public"]
MASTER = next((Path("__ROOT_FIGURE_DECK__")).rglob(
    "Revised_Figures_20261123_submission_copy_v2.pptx"))
AUDIT = {"mother_deck_sha256": sha256(MASTER.read_bytes()).hexdigest()}


def read(path):
    return pd.read_csv(DATA / path)


def get_id(shape):
    return int(shape.find("./*/p:cNvPr", NS).get("id"))


def get_shapes(slide):
    return {get_id(shape): shape for shape in tree(slide)[2:]}


def append_svg(slide, svg, width, x=0, y=0, *, place=None):
    new_id = max(int(i) for i in slide.xpath(".//p:cNvPr/@id", namespaces=NS))
    return convert_svg(svg, slide, width, x, y, identifier=new_id, place=place)


def figure_svg(fig, *, transparent=False):
    stream = BytesIO()
    fig.savefig(stream, format="svg", transparent=transparent)
    plt.close(fig)
    return E.fromstring(stream.getvalue())


def place_layers(slide, keys, svg, width=179):
    st = tree(slide)
    old = get_shapes(slide)
    insert_at = min(st.index(old[key]) for key in keys)
    first_new_index = len(st)
    append_svg(slide, svg, width)
    new_shapes = list(st)[first_new_index:]
    for key in keys:
        st.remove(old[key])
    for offset, shape in enumerate(new_shapes):
        st.insert(insert_at + offset, shape)


def data_distribution(slide):
    # A fixed axis is recoverable from the original 32 point coordinates per facet.
    # Recompute all eight-city box statistics and move only the data artists.
    nodes = get_shapes(slide)
    old = pd.read_csv(ROOT / "v21_Figure5_relayout_20261118/source_data/boxplot_city_values.csv")
    new = read("four_stage.csv")
    first_box = [524, 601, 678, 754, 828]
    first_point = [550, 627, 704, 780, 854]
    scale_checks, new_stats = [], []
    for typ, box_id, point_id in zip(["total", *TYPES], first_box, first_point, strict=True):
        idx = pd.MultiIndex.from_product([STAGES, CITIES], names=["stage", "city"])
        a = old[old.type.eq(typ)].set_index(["stage","city"]).loc[idx].DR.to_numpy()
        b = new[new.type.eq(typ)].set_index(["stage","city"]).loc[idx].DR.to_numpy()
        def xfrm(key):
            return nodes[key].find("./p:spPr/a:xfrm", NS)
        def edge(key):
            tr = xfrm(key)
            return (int(tr.find("a:off",NS).get("y")), int(tr.find("a:ext",NS).get("cy")))
        def position(key, y0, y1):
            tr = xfrm(key)
            tr.find("a:off", NS).set("y", str(round(min(y0, y1))))
            tr.find("a:ext", NS).set("cy", str(max(round(abs(y1-y0)), 0)))

        coords = [edge(point_id+k) for k in range(32)]
        centres = np.array([y+h/2 for y,h in coords])
        slope, intercept = np.polyfit(a, centres, 1)
        residual = float(np.max(np.abs(slope*a+intercept-centres)))
        assert residual < 20, (typ, residual, point_id)
        scale_checks.append({"type":typ, "calibration_residual_mm":residual/EMU})
        for k, (prev, cur, (y, h)) in enumerate(zip(a,b,coords,strict=True)):
            if abs(cur-prev)>1e-9:
                position(point_id+k, y+slope*(cur-prev), y+h+slope*(cur-prev))
        def box_stats(values):
            q1, q3 = np.quantile(values, [.25,.75])
            keep = values[(values>=q1-1.5*(q3-q1)) & (values<=q3+1.5*(q3-q1))]
            return np.quantile(keep,[0,.25,.5,.75,1]), len(keep)
        for j, stage in enumerate(STAGES):
            prev, _ = box_stats(a[j*8:(j+1)*8])
            vals, kept = box_stats(b[j*8:(j+1)*8])
            bounds = [(3,1),(1,0),(4,3),(0,0),(4,4),(2,2)]
            ids = [box_id+5*j+i for i in range(5)] + [box_id+20+j]
            for key,(lo,hi) in zip(ids,bounds,strict=True):
                y,h = edge(key)
                expected = sorted([slope*prev[lo]+intercept, slope*prev[hi]+intercept])
                assert max(abs(y-expected[0]),abs(y+h-expected[1])) < 35, (typ,stage,key,y,h,expected)
                if max(abs(vals[lo]-prev[lo]),abs(vals[hi]-prev[hi])) > 1e-9:
                    ys = sorted([slope*vals[lo]+intercept,slope*vals[hi]+intercept])
                    position(key,*ys)
            new_stats.append(dict(type=typ,stage=stage,kept=kept,min=vals[0],q1=vals[1],
                                  median=vals[2],q3=vals[3],max=vals[4]))
    pd.DataFrame(new_stats).to_csv(QA / "Fig5b_box_statistics.csv",index=False)
    AUDIT["Fig5b"] = scale_checks


def pooled_donut(slide):
    source = read("Functional_absolute_difference_shares.csv")
    plt.rcParams.update({"font.family":"Arial","font.size":6,"svg.fonttype":"none","text.color":"#273640"})
    W,H = 179,260
    fig = plt.figure(figsize=(W/25.4,H/25.4))
    ax = fig.add_axes([(112-11)/W,1-(88.74+22)/H,22/W,22/H])
    vals = source[source.stage.eq("deployable")].set_index("type").loc[TYPES].absolute_difference_share_percent.to_numpy()
    assert np.isclose(vals.sum(),100)
    colors = ["#BF9000","#277EAF","#7C7C7C","#548235"]
    wedges, _ = ax.pie(vals,startangle=90,counterclock=False,radius=1,colors=colors,
                      wedgeprops=dict(width=.57,edgecolor="white",linewidth=.55))
    for k,(w,value) in enumerate(zip(wedges,vals,strict=True)):
        theta=np.deg2rad((w.theta1+w.theta2)/2)
        c,s=np.cos(theta),np.sin(theta)
        if value>=9:
            ax.text(.73*c,.73*s,f"{value:.1f}",ha="center",va="center",fontsize=5.5,color="white")
        else:
            ax.annotate(f"{value:.1f}",xy=(.84*c,.84*s),xytext=(-.4,1.07) if k==0 else (1.10,.72),
                       ha="center",va="center",fontsize=5.5,arrowprops=dict(
                           arrowstyle="-",lw=.4,color=colors[k],shrinkA=1,shrinkB=0))
    ax.set_xlim(-1.10,1.20)
    ax.set_ylim(-1.1,1.16)
    ax.set_axis_off()
    place_layers(slide,range(939,949),figure_svg(fig,transparent=True))
    AUDIT["Fig5c_deployable_percent"] = vals.tolist()


def rectangle(st, ident, name, x, y, w, h, fill):
    node = el("p","sp",st)
    nv = el("p","nvSpPr",node)
    el("p","cNvPr",nv,id=ident,name=name)
    el("p","cNvSpPr",nv)
    el("p","nvPr",nv)
    props = el("p","spPr",node)
    xf = el("a","xfrm",props)
    el("a","off",xf,x=round(x*EMU),y=round(y*EMU))
    el("a","ext",xf,cx=round(w*EMU),cy=round(h*EMU))
    g = el("a","prstGeom",props,prst="rect")
    el("a","avLst",g)
    el("a","srgbClr",el("a","solidFill",props),val=fill)
    el("a","noFill",el("a","ln",props))
    return node


def economics(slide):
    st = tree(slide)
    old = get_shapes(slide)
    # The visible geometry in the v2 layers fixes the axis and cell placements.
    # Values below are redrawn as native rectangles, lines and diamonds.
    exact = read("Figure5de_physical_baseline.csv").pivot(
        index="city",columns="functional_class",values="amplification_pp").loc[NAMES, CLASSES]
    script = ROOT / "Figure5_mechanism_importance/build_figure5.py"
    heat_fn = next(f for f in ast.parse(script.read_text(encoding="utf-8")).body
                   if isinstance(f,ast.FunctionDef) and f.name=="heatmap_color")
    scope = {"np":np}
    exec(compile(ast.Module(body=[heat_fn],type_ignores=[]),str(script),"exec"),scope)
    color = scope["heatmap_color"]
    index = st.index(old[1293])
    st.remove(old[1293])
    ident=max(int(i) for i in slide.xpath(".//p:cNvPr/@id",namespaces=NS))+1
    for row, values in enumerate(exact.itertuples(index=False,name=None)):
        for col,val in enumerate(values):
            rgb=color(val)
            box=rectangle(st,ident,f"{NAMES[row]} · {CLASSES[col]} heatmap",107.15+14.54*col,
                          201.70+2.76*row,14.42,2.68,"".join(f"{c:02X}" for c in rgb))
            st.insert(index,box)
            index+=1
            ident+=1
            label = old[1320+row*4+col]
            label.find(".//a:t",NS).text=f"{val:+.1f}".replace("-","−")
            clr = label.find(".//a:rPr/a:solidFill/a:srgbClr",NS)
            if clr is not None:
                clr.set("val","FFFFFF" if np.dot(rgb,[.299,.587,.114])<137 else "273640")

    econ = read("economics.csv")
    econ = -econ[econ.type.eq("total")].set_index("city").loc[CITIES,[
        "generation_revenue_gain","annualized_cost_saving","net_value_gain"]]/1e9
    np.testing.assert_allclose(econ.iloc[:,0]+econ.iloc[:,1],econ.iloc[:,2])
    width,height=179,260
    fig=plt.figure(figsize=(width/25.4,height/25.4))
    ax=fig.add_axes([.0,.0,1.,1.],xlim=(0,width),ylim=(height,0))
    ax.set_axis_off()
    zero, mm=76.81,8.583
    x=lambda v:zero+mm*v
    def bar(left,right,y,c):
        ax.add_patch(plt.Rectangle((min(left,right),y-.76),abs(right-left),1.52,
                     fc=c,ec="white",linewidth=.24))
    c1,c2,ink="#6E90A5","#B4BEC4","#253640"
    for i,(income,cost,total) in enumerate(econ.itertuples(index=False,name=None)):
        y=203.02+2.76*i
        bar(zero,x(income),y,c1)
        start=income if income*cost>0 else 0
        bar(x(start),x(start+cost),y,c2)
        ax.scatter(x(total),y,marker="D",s=14,c=ink,zorder=4,linewidths=0)
    ax.plot([zero,zero],[201.65,223.8],c="#9AA8AE",lw=.58,zorder=3)
    ax.plot([14.85,84.65],[223.8,223.8],c="#20272c",lw=.62)
    for tick in [-6,-4,-2,0]:
        ax.plot([x(tick),x(tick)],[223.8,224.45],c="#20272c",lw=.55)
    for cx,c in [(16.4,c1),(37.5,c2)]:
        ax.add_patch(plt.Rectangle((cx-1.02,231.83),2.04,1.28,fc=c,ec="none"))
    ax.scatter(55.25,232.48,marker="D",s=12,c=ink,linewidths=0)
    place_layers(slide,[1292],figure_svg(fig,transparent=True))
    AUDIT["Fig5e_Urumqi_billion_CNY_per_year"]=econ.loc[CITIES[6]].to_dict()
    AUDIT["Fig5f_Urumqi_pp"]=exact.loc["Urumqi"].to_dict()


def city_donuts(slide):
    folder=ROOT/"Figure5_city_function_donuts_20261123"
    sys.path.insert(0,str(folder))
    source=(folder/"draw_submission_donuts.py").read_text(encoding="utf-8")
    source=source.replace('pd.read_csv(HERE / "City_function_stage_shares.csv")',
                           f"pd.read_csv(Path({str(DATA/'City_function_stage_shares.csv')!r}))")
    # The existing plotter tests all 32 labels for text collisions before export.
    source=source.replace('stem = HERE / "City_stage_donuts_Nature_Communications"', 
                           f'stem = Path({str(QA/"SI_Fig9_full_regenerated")!r})')
    exec(compile(source,str(folder/"draw_submission_donuts.py"),"exec"),
         {"__file__":str(folder/"draw_submission_donuts.py"),"__name__":"__main__"})
    svg=E.parse(str(QA/"SI_Fig9_full_regenerated.svg")).getroot()
    st=tree(slide)
    first_new=len(st)
    targets={"Deployable":505,"Net revenue":506}
    def classify(node,_):
        box=extent([node])
        x=((box[0]+box[2])/2/EMU-.25)/(178.5/180)
        y=((box[1]+box[3])/2/EMU-2)/(178.5/180)
        if int((y-12.1)//18.45) != 6:
            return None
        col=int(np.argmin(np.abs(np.array([39.4,79.2,119.,158.8])-x)))
        return {2:"Deployable",3:"Net revenue"}.get(col)
    _, sets=append_svg(slide,svg,178.5,.25,2,place=classify)
    for node in list(st)[first_new:]:
        st.remove(node)
    for stage, ident in targets.items():
        old=get_shapes(slide)[ident]
        pos=st.index(old)
        name=old.find("p:nvGrpSpPr/p:cNvPr",NS).get("name")
        new=group(st,sets[stage],name,ident)
        st.remove(old)
        st.insert(pos,new)
        assert len(new.xpath(".//a:t",namespaces=NS))==6
    labels=slide.xpath(".//p:grpSp[p:nvGrpSpPr/p:cNvPr[@id='505' or @id='506']]//a:t/text()",namespaces=NS)
    for label in ["3.3","18.8","12.4","65.4","84.2%","1.1","7.3","10.4","81.2","88.5%"]:
        assert label in labels,(label,labels)
    AUDIT["SI_Fig9_Urumqi_labels"]=labels


def main():
    with ZipFile(MASTER) as archive:
        original={path:archive.read(path) for path in archive.namelist()}
    parts=dict(original)
    for page, edits in [(5,[data_distribution,pooled_donut,economics]),(9,[city_donuts])]:
        key=f"ppt/slides/slide{page}.xml"
        slide=E.fromstring(parts[key])
        for edit in edits:
            edit(slide)
        ids=slide.xpath(".//p:cNvPr/@id",namespaces=NS)
        assert len(ids)==len(set(ids)),page
        parts[key]=xml(slide)
    output=PACKAGE/"Fig5_SI9_editable.pptx"
    with ZipFile(output,"w",ZIP_DEFLATED,compresslevel=4) as archive:
        for name,blob in parts.items():
            archive.writestr(name,blob)
    with ZipFile(output) as archive:
        assert archive.testzip() is None
    AUDIT["changed_parts"]=[k for k in parts if parts[k]!=original[k]]
    (QA/"Fig5_SI9_check.json").write_text(json.dumps(AUDIT,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(AUDIT,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()


