from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
INPUT=Path(r'__ROOT_DRIVE_L__\PV_Review\NineCity_2018_daily_dekad_6GPU_v1')
FROZEN=BASE/'TreeOmission_FullChain_CBRAFullRoof_2018_20261027'
OLD=BASE/'nine_city_chain_uncertainty'
FINAL=BASE/'eleven_city_weather_tariffs'
XIAN=BASE/'xian_xixian_boundary_chain'
RAD=Path(r'__ROOT_DRIVE_N__\1.SourceData\SunRadiaton\stage2_results_CBRAROI')
CF=Path(r'__ROOT_DRIVE_N__\2.Statistic\Capacity\CF_maps')
CITIES=['南京','上海','重庆','北京','沈阳市','广州市','乌鲁木齐市','西安市','四平市']
TYPES=['rural','urban_residential','industry','public']
SCENES=['daily','dekad']
LOW24=(1<<24)-1
