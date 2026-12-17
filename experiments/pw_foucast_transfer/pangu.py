"""Retrospective ERA5 -> global Pangu forecasts -> regional, aligned features.

No atmospheric analysis at a target time is used as a forecast. Forecasts for
each sample all descend from one initialization no later than its issue time.
"""
import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from core import HERE, json_write, sha256, peak_process_ram_bytes, source_sha256
from data import feature_file, load_rows, parse_time, read_feature, tag, validate_manifest

LEVELS = [1000,925,850,700,600,500,400,300,250,200,150,100,50]
UPPER_NAMES = ['geopotential','specific_humidity','temperature','u_component_of_wind','v_component_of_wind']
SURFACE_NAMES = ['mean_sea_level_pressure','10m_u_component_of_wind','10m_v_component_of_wind','2m_temperature']


def selected_rows(cfg, limit):
    validate_manifest(cfg)
    rows = load_rows(cfg)
    return rows[:limit] if limit else rows


def era5_plan(cfg, limit=0):
    rows = selected_rows(cfg, limit)
    cycles = sorted({r['initialization_utc'] for r in rows})
    hours = sum(math.ceil(max((parse_time(r['issue_utc']) - parse_time(c)).total_seconds()/3600
                   + 200/60 for r in rows if r['initialization_utc'] == c)) for c in cycles)
    return {'sample_count': len(rows), 'initialization_count': len(cycles), 'cycles_utc': cycles,
            'initial_state_bytes_float32': len(cycles)*69*721*1440*4,
            'one_initial_state_bytes_float32': 69*721*1440*4,
            'normalized_feature_bytes_float32': len(rows)*20*20*32*32*4,
            'one_hour_pangu_steps': hours,
            'pangu_runtime_formula': f'{hours} * measured_seconds_per_global_step',
            'download_bytes': 'Unknown until CDS compression and request sizes are measured',
            'source': 'ERA5-initialized retrospective hindcast; not operational forecast skill'}


def initial_dir(cfg, cycle):
    return Path(cfg['work_root'])/'initial_states'/tag(parse_time(cycle))


def download_era5(cfg, limit):
    """Requires a CDS account, accepted dataset terms, and ~/.cdsapirc.

    https://cds.climate.copernicus.eu/how-to-api
    """
    import cdsapi
    plan = era5_plan(cfg, limit)
    client = cdsapi.Client()
    for cycle in plan['cycles_utc']:
        stamp = parse_time(cycle)
        folder = initial_dir(cfg, cycle)
        folder.mkdir(parents=True, exist_ok=True)
        common = {'product_type': ['reanalysis'], 'year': [f'{stamp.year:04}'],
                  'month': [f'{stamp.month:02}'], 'day': [f'{stamp.day:02}'],
                  'time': [f'{stamp.hour:02}:00'], 'data_format': 'netcdf',
                  'download_format': 'unarchived', 'grid': [0.25,0.25]}
        for kind, dataset, variables in [
            ('upper','reanalysis-era5-pressure-levels',UPPER_NAMES),
            ('surface','reanalysis-era5-single-levels',SURFACE_NAMES)]:
            request = dict(common, variable=variables)
            if kind == 'upper':
                request['pressure_level'] = [str(x) for x in LEVELS]
            out = folder/(kind+'.nc')
            if not out.exists():
                tmp = folder/(kind+'.partial.nc')
                client.retrieve(dataset, request, str(tmp))
                tmp.replace(out)
            json_write(folder/(kind+'_request.json'), {'dataset':dataset, 'request':request})
        print('ERA5 downloaded:', cycle, flush=True)


def field_from_netcdf(dataset, names, cycle, upper):
    """Canonicalize a single initial state; reject unsupported axes instead of guessing."""
    import netCDF4
    def coord(options):
        for name in options:
            if name in dataset.variables:
                return name
        raise ValueError(f'NetCDF missing coordinate {options}')
    latname = coord(['latitude','lat'])
    lonname = coord(['longitude','lon'])
    timename = coord(['valid_time','time'])
    lat = np.asarray(dataset[latname][:], float)
    lon = np.asarray(dataset[lonname][:], float) % 360
    lati, loni = np.argsort(-lat), np.argsort(lon)
    if len(lat)!=721 or len(lon)!=1440 or not np.allclose(lat[lati],np.linspace(90,-90,721)) or not np.allclose(lon[loni],np.arange(1440)*.25):
        raise ValueError('Pangu requires the complete global 0.25-degree grid')
    tv = dataset[timename]
    times = netCDF4.num2date(tv[:], tv.units, only_use_cftime_datetimes=False)
    matches = [i for i,t in enumerate(np.atleast_1d(times)) if t.strftime('%Y-%m-%dT%H:%M:%S') == parse_time(cycle).strftime('%Y-%m-%dT%H:%M:%S')]
    if len(matches)!=1:
        raise ValueError('NetCDF does not contain exactly one requested initialization time')
    levelname = coord(['pressure_level','level','isobaricInhPa']) if upper else None
    if upper:
        levels = list(np.asarray(dataset[levelname][:],int))
        leveli = [levels.index(x) for x in LEVELS]
    fields = []
    for aliases in names:
        variable = next((dataset[n] for n in aliases if n in dataset.variables),None)
        if variable is None:
            raise ValueError(f'Missing ERA5 variable {aliases}')
        dims = list(variable.dimensions)
        if timename not in dims:
            raise ValueError(f'Missing time dimension on {variable.name}')
        selection = [slice(None)]*len(dims)
        selection[dims.index(timename)] = matches[0]
        arr = variable[tuple(selection)]
        if np.ma.isMaskedArray(arr) and np.ma.getmaskarray(arr).any():
            raise ValueError(f'Missing global atmospheric cells in {variable.name}')
        arr = np.asarray(arr,dtype=np.float32)
        dims.remove(timename)
        expected = ([levelname] if upper else [])+[latname,lonname]
        if sorted(dims)!=sorted(expected):
            raise ValueError(f'Unsupported NetCDF dimensions {dims}; expected {expected}')
        arr = arr.transpose([dims.index(x) for x in expected])
        if upper:
            arr = arr[leveli]
        arr = arr[...,lati,:][...,loni]
        fields.append(arr)
    result = np.stack(fields)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite global initial state')
    return result


def pack_era5(cfg, limit):
    import netCDF4
    for cycle in era5_plan(cfg,limit)['cycles_utc']:
        folder = initial_dir(cfg,cycle)
        upper_names = [('z','geopotential'),('q','specific_humidity'),('t','temperature'),
                       ('u','u_component_of_wind'),('v','v_component_of_wind')]
        surface_names = [('msl','mean_sea_level_pressure'),('u10','10u','10m_u_component_of_wind'),
                         ('v10','10v','10m_v_component_of_wind'),('t2m','2t','2m_temperature')]
        files = []
        for kind,names in [('upper',upper_names),('surface',surface_names)]:
            path=folder/(kind+'.nc')
            with netCDF4.Dataset(path) as nc:
                # CDS ERA5 variables use SI units; do not accept geopotential HEIGHT.
                z = nc.variables.get('z',nc.variables.get('geopotential'))
                if kind=='upper' and z is not None and getattr(z,'units','') in ('m','gpm'):
                    raise ValueError('Expected geopotential, not geopotential height')
                value=field_from_netcdf(nc,names,cycle,kind=='upper')
            out=folder/('input_'+kind+'.npy')
            np.save(out,value)
            files.append({'path':str(path),'sha256':sha256(path)})
        json_write(folder/'provenance.json',{'initialization_utc':cycle,'source':'ERA5 retrospective reanalysis',
                   'source_files':files,'upper_order':['Z','Q','T','U','V'],'pressure_levels_hpa':LEVELS,
                   'surface_order':['MSLP','U10','V10','T2M'],'hindcast_not_operational':True})
        print('Packed global initial state:',cycle,flush=True)


def crop_upper(upper, bbox):
    """Select physical levels and interpolate onto regional 32x32 cell centers."""
    if upper.shape != (5,13,721,1440):
        raise ValueError(f'Unexpected global Pangu shape {upper.shape}')
    west,north,east,south = bbox
    if not (0<west<east<359 and -89<south<north<89):
        raise ValueError('This regional implementation excludes poles/date-line crossings')
    lat = np.linspace(90,-90,721)
    lon = np.arange(1440)*.25
    # Crop before interpolation, avoiding a full global transpose/copy every hour.
    li = np.flatnonzero((lat>=south-.5)&(lat<=north+.5))
    lj = np.flatnonzero((lon>=west-.5)&(lon<=east+.5))
    native = upper[:,2:6,li[0]:li[-1]+1,lj[0]:lj[-1]+1].reshape(20,len(li),len(lj))
    y = north-(np.arange(32)+.5)*(north-south)/32
    x = west+(np.arange(32)+.5)*(east-west)/32
    yy,xx=np.meshgrid(y,x,indexing='ij')
    f=RegularGridInterpolator((lat[li][::-1],lon[lj]),native[:,::-1,:].transpose(1,2,0),bounds_error=True)
    return f(np.stack([yy,xx],-1)).transpose(2,0,1).astype(np.float32)


def normalize_selected(physical):
    stats=json.loads((HERE/'pangu_statistics.json').read_text())
    mean=np.asarray(stats['mean_pangu'],np.float32)[:,2:6].reshape(20,1,1)
    std=np.asarray(stats['std_pangu'],np.float32)[:,2:6].reshape(20,1,1)
    return (physical-mean)/std


def interpolate_forecast(regional, issue_hours):
    """Ten-minute targets interpolated from forecasts of one fixed initialization."""
    if issue_hours < 0:
        raise ValueError('Forecast initialization is after issue time')
    lead=issue_hours+np.arange(1,21)/6
    if math.ceil(float(lead[-1]))>=len(regional):
        raise ValueError('Not enough forecast hours for the last target')
    lower=np.floor(lead).astype(int)
    weight=(lead-lower).astype(np.float32)[:,None,None,None]
    return (1-weight)*regional[lower]+weight*regional[np.minimum(lower+1,len(regional)-1)]


def generate_features(cfg, limit, allow_cpu=False):
    import onnxruntime as ort
    rows=selected_rows(cfg,limit)
    provider=cfg['onnx_provider']
    if provider=='CPUExecutionProvider' and not allow_cpu:
        raise ValueError('CPU global Pangu inference needs explicit --allow-cpu')
    if provider not in ort.get_available_providers():
        raise RuntimeError(f'{provider} unavailable; installed providers: {ort.get_available_providers()}')
    options=ort.SessionOptions()
    options.enable_cpu_mem_arena=False
    options.enable_mem_pattern=False
    options.enable_mem_reuse=False
    options.intra_op_num_threads=1
    # Official model is the ONE-HOUR Pangu model, iterated for the necessary horizon.
    # https://onnxruntime.ai/docs/api/python/api_summary.html
    session=ort.InferenceSession(cfg['pangu_model'],sess_options=options,providers=[provider])
    if session.get_providers()[0]!=provider:
        raise RuntimeError('Requested ONNX execution provider was not activated')
    model_hash=sha256(cfg['pangu_model'])
    if Path(cfg['pangu_model']).name != 'pangu_weather_1.onnx':
        raise ValueError('Use the official one-hour pangu_weather_1.onnx model for hourly iteration')
    cycles=sorted({r['initialization_utc'] for r in rows})
    log=[]
    for cycle in cycles:
        group=[r for r in rows if r['initialization_utc']==cycle]
        pending=[]
        for r in group:
            if feature_file(cfg,r).exists():
                read_feature(cfg,r)
                with np.load(feature_file(cfg,r),allow_pickle=False) as z:
                    if json.loads(str(z['metadata'])).get('pangu_model_sha256')!=model_hash:
                        raise ValueError('Cached features use a different Pangu model')
            else:
                pending.append(r)
        if not pending:
            continue
        folder=initial_dir(cfg,cycle)
        provenance=json.loads((folder/'provenance.json').read_text())
        if provenance['initialization_utc']!=cycle or not provenance['hindcast_not_operational']:
            raise ValueError('Initial state provenance mismatch')
        upper=np.load(folder/'input_upper.npy').astype(np.float32)
        surface=np.load(folder/'input_surface.npy').astype(np.float32)
        if upper.shape!=(5,13,721,1440) or surface.shape!=(4,721,1440):
            raise ValueError('Pangu requires full global atmospheric initial states')
        n=math.ceil(max((parse_time(r['issue_utc'])-parse_time(cycle)).total_seconds()/3600+200/60 for r in pending))
        regional=[normalize_selected(crop_upper(upper,cfg['bbox']))]
        start=time.perf_counter()
        for hour in range(1,n+1):
            upper,surface=session.run(['output','output_surface'],{'input':upper,'input_surface':surface})
            if not np.isfinite(upper).all() or not np.isfinite(surface).all():
                raise ValueError('Nonfinite global Pangu forecast')
            regional.append(normalize_selected(crop_upper(upper,cfg['bbox'])))
        regional=np.stack(regional)
        initial_hashes={name:sha256(folder/name) for name in ('input_upper.npy','input_surface.npy')}
        for r in pending:
            offset=(parse_time(r['issue_utc'])-parse_time(cycle)).total_seconds()/3600
            feature=interpolate_forecast(regional,offset)
            metadata={'issue_utc':r['issue_utc'],'initialization_utc':cycle,'bbox':cfg['bbox'],
                      'lead_minutes':list(range(10,201,10)), 'normalization_sha256':source_sha256(HERE/'pangu_statistics.json'),
                      'pangu_model_sha256':model_hash,'initial_state_hashes':initial_hashes,
                      'source':'ERA5-initialized retrospective Pangu hindcast',
                      'levels_hpa':[850,700,600,500],'variables':['Z','Q','T','U','V'],
                      'provider':provider,'initial_provenance':provenance}
            path=feature_file(cfg,r)
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,features=feature.astype(np.float32),metadata=json.dumps(metadata))
            tmp.replace(path)
            read_feature(cfg,r)
        log.append({'initialization_utc':cycle,'steps':n,'seconds':time.perf_counter()-start,
                    'samples':len(pending),'peak_process_ram_bytes':peak_process_ram_bytes()})
        json_write(Path(cfg['work_root'])/'pangu_runtime.json',log)
        print(log[-1],flush=True)
    return {'cycles_processed':len(log),'samples_requested':len(rows),'provider':provider}
