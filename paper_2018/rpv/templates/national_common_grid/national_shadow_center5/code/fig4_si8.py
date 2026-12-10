from national_final import *
import sys
import shutil

def si8():
    src=ROOT/'Four_layer_urban_density_relief_0_500/draw_four_layers.py'
    dest=OUT/'figures/project/SI8'
    for sub in ['source_data','qa','artwork','previews']:(dest/sub).mkdir(exist_ok=True,parents=True)
    for f in ['Joint_heatmap_values','Marginal_mean_profiles','Grouping_sample_shares']:
        shutil.copyfile(SC/f'{f}.csv',dest/'source_data'/f'{f}.csv')
    s=src.read_text(encoding='utf8')
    s=s.replace('precision = 1 if axis == "density" else 3','precision = 1')
    first=s.index('            interval = ["0–5.07%"')
    s=s[:first]+'            interval = f"{row.lower:.2f}–{row.upper:.2f}%"'+s[s.index('\n',first):]
    s=s.replace('All 1,868,615 samples retained.', 'All 2,260,409 grids included.')
    n=(pd.read_csv(SC/'Joint_heatmap_values.csv').n<30).sum()
    s=s.replace('(3 groups)',f'({n} groups)').replace('Urban building density','Building density').replace('urban density and relief','building density and relief')
    # Retain the reference plate and panel labels. The figure caption provides the title.
    s='\n'.join(line for line in s.splitlines() if 'ax.text(12, 218,' not in line and 'ax.text(12, 211,' not in line)
    s=s.replace('native_samples_unchanged=True','unified_cells=2260409').replace('density_groups_unchanged=True','spherical_grouping=True')
    new=dest/'draw_four_layers.py';new.write_text(s,encoding='utf8')
    exec(compile(s,str(new),'exec'),dict(__file__=str(new),__name__='__main__'))
    for ext in ['png','tiff','svg']:
        p,=list((dest/'artwork').glob('*.'+ext));shutil.copyfile(p,OUT/'figures'/('SI_Fig8_20261130.'+ext))
def fig4():
    sys.argv=sys.argv[:1]
    dest=OUT/'figures/project/Figure4'
    for sub in ['artwork','previews','source_data','qa','build']:(dest/sub).mkdir(exist_ok=True,parents=True)
    script=ROOT/'Figure4_original_ce_right_stack_20261119/draw_figure.py'
    s=script.read_text(encoding='utf8')
    start=s.index('OUT=');end=s.index('sys.path.insert',start)
    s=s[:start]+f'OUT=Path({str(dest)!r})\nROOT=Path({str(ROOT)!r})\n'+s[end:]
    s=s.replace("ROOT/'figures_redraw/source_data/Figure4_five_class_statistics.csv'",repr(str(SC/'Fig4_statistics.csv')))
    s=s.replace("ROOT/f'v14_portrait/source_data/Figure4_{key}_010deg.csv'","Path("+repr(str(SC))+")/f'map_{key}.csv'")
    edges=pd.read_csv(SC/'urban_density_cutpoints.csv')
    labels=[f'{r.lower*100:.2f}–{r.upper*100:.2f}'.replace('0.00–','0–').replace('–100.00','–100') for r in edges.itertuples()]
    s=s.replace('tables={key:',f"m.LABELS['density']={labels!r}\nm.LABELS['terrain']=['0–100','100–200','200–300','300–400','≥400']\ntables={{key:")
    s=s.replace("('density','c',","('density','b',").replace("('terrain','e',","('terrain','c',")
    s=s[:s.index("qa=dict(passed=True")]
    new=dest/'draw.py';new.write_text(s,encoding='utf8')
    exec(compile(s,str(new),'exec'),dict(__file__=str(new),__name__='__main__'))
if __name__=='__main__':(si8 if sys.argv[1]=='si8' else fig4)()
