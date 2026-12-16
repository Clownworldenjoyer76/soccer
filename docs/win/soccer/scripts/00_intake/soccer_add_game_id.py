#!/usr/bin/env python3
"""Attach verified master IDs to final scores, retain unmatched scores, prevent duplicate fixtures."""
from __future__ import annotations
import csv
import io
import os
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
DIRTY_SCORES_ROOT = BASE / '05_final_scores/results/final_scores_dirty'
GAMES_DIR = BASE / '00_intake/games'
OUTPUT_ROOT = BASE / '05_final_scores/results/final_scores'
ERROR_DIR = BASE / '05_final_scores/errors'
ERROR_LOG = ERROR_DIR / '01_soccer_add_game_id_errors.txt'
SUMMARY_LOG = ERROR_DIR / '01_soccer_add_game_id_summary.txt'
FINAL_SCORES_REQUIRED = ['sport','league','match_date','match_time','home_team','away_team','home_score','away_score']
GAMES_REQUIRED = ['game_id','sport','league','match_date','match_time','home_team','away_team']
OUTPUT_COLUMNS = ['sport','league','game_id','game_date','match_time','home_team','away_team','home_score','away_score']
LEAGUES = {'epl','bundesliga','laliga','ligue1','mls','seriea'}

def log(path, msg):
    with path.open('a', encoding='utf-8') as f:
        f.write(f'[{datetime.now().isoformat()}] {msg}\n')

def read_rows(path, required):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not set(required) <= set(reader.fieldnames):
            raise ValueError(f'Invalid CSV schema: {path}')
        for line,row in enumerate(reader,2):
            if None in row or any(row.get(k) is None for k in required):
                raise ValueError(f'Malformed CSV: {path}:{line}')
            yield {k: str(row[k]).strip() for k in required},line

def fixture(r, date='match_date'):
    k = tuple(r[x].strip().casefold() for x in ('league',date,'home_team','away_team'))
    if k[0] not in LEAGUES or not all(k) or k[2]==k[3]:
        raise ValueError(f'Invalid fixture: {k}')
    datetime.strptime(k[1],'%Y_%m_%d')
    return k

def ident(v):
    v=str(v).strip()
    if not v or v.casefold() in {'nan','none','<na>'}: return ''
    if v.endswith('.0'): v=v[:-2]
    if not v.isdigit() or int(v)<=0: raise ValueError(f'Invalid game ID: {v}')
    return str(int(v))

def score(v):
    n=float(v)
    if not n.is_integer() or n<0: raise ValueError(f'Invalid score: {v}')
    return str(int(n))

def atomic(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',newline='',dir=path.parent,delete=False) as f:
        temp=Path(f.name)
        writer=csv.DictWriter(f,fieldnames=OUTPUT_COLUMNS,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    try: os.replace(temp,path)
    finally: temp.unlink(missing_ok=True)

def collect():
    masters={}; ids={}; by_pair=defaultdict(list)
    master_files=sorted(GAMES_DIR.glob('*.csv'))
    if not master_files: raise FileNotFoundError(f'No master files: {GAMES_DIR}')
    for path in master_files:
        for r,line in read_rows(path,GAMES_REQUIRED):
            k=fixture(r); gid=ident(r['game_id'])
            if k[1]!=path.name[:10]: raise ValueError(f'Off-date master: {path}:{line}')
            if not gid: continue
            if k in masters and ident(masters[k]['game_id'])!=gid: raise ValueError(f'Conflicting master IDs: {k}')
            if gid in ids and ids[gid]!=k: raise ValueError(f'Master ID collision: {gid}')
            if k not in masters:
                masters[k]=r;ids[gid]=k;by_pair[(k[0],*sorted(k[2:]))].append(k)
    files=sorted(DIRTY_SCORES_ROOT.glob('*/*.csv'))
    if not files: raise FileNotFoundError(f'No dirty score files: {DIRTY_SCORES_ROOT}')
    canonical={}; locations={}; id_to_key={}; missing=duplicates=corrected=source_rows=0
    for path in files:
        for r,line in read_rows(path,FINAL_SCORES_REQUIRED):
            source_rows+=1; k=fixture(r); source=f'{path}:{line}'
            if k[0]!=path.parent.name.casefold() or k[1]!=path.name[:10]: raise ValueError(f'Source date/league mismatch: {source}')
            if r['sport'].casefold()!='soccer': raise ValueError(f'Invalid sport: {source}')
            hs,aws=score(r['home_score']),score(r['away_score']); game=masters.get(k); target=k
            if game is None:
                date=datetime.strptime(k[1],'%Y_%m_%d')
                candidates=[x for x in by_pair.get((k[0],*sorted(k[2:])),[]) if abs((datetime.strptime(x[1],'%Y_%m_%d')-date).days)<=1]
                if candidates:
                    distance=min(abs((datetime.strptime(x[1],'%Y_%m_%d')-date).days) for x in candidates)
                    closest=[x for x in candidates if abs((datetime.strptime(x[1],'%Y_%m_%d')-date).days)==distance]
                    if len(closest)==1:
                        target=closest[0];game=masters[target]
                        if target[2]!=k[2]: hs,aws=aws,hs
                        corrected+=1;log(SUMMARY_LOG,f'FALLBACK MATCH | {source} | {k} -> {target} | game_id={game["game_id"]}')
                    else: log(ERROR_LOG,f'AMBIGUOUS GAME_ID MATCH | {source} | {closest}')
            gid=ident(game['game_id']) if game else ''
            if not gid:
                missing+=1;log(ERROR_LOG,f'MISSING GAME_ID | {source} | {k} | score retained without fabricated ID')
            result={'sport':'soccer','league':target[0],'game_id':gid,'game_date':target[1],
                    'match_time':(game['match_time'] if game and game['match_time'] else r['match_time']),
                    'home_team':game['home_team'] if game else r['home_team'],'away_team':game['away_team'] if game else r['away_team'],
                    'home_score':hs,'away_score':aws}
            if gid and gid in id_to_key and id_to_key[gid]!=target: raise ValueError(f'Final score ID collision: {gid} | {source}')
            if target in canonical:
                old=canonical[target]
                if (old['home_score'],old['away_score'])!=(hs,aws) or (old['game_id'] and gid and old['game_id']!=gid):
                    raise ValueError(f'Conflicting duplicate final score: {target} | {locations[target]} | {source}')
                duplicates+=1;log(SUMMARY_LOG,f'DUPLICATE SCORE COLLAPSED | {target} | {locations[target]} | {source}')
                if gid and not old['game_id']: canonical[target]=result;locations[target]=source
            else: canonical[target]=result;locations[target]=source
            if gid:id_to_key[gid]=target
    # Never resolve a reversed duplicate without a verified master identity.
    for k in canonical:
        rev=(k[0],k[1],k[3],k[2])
        if rev in canonical: raise ValueError(f'Unresolved reversed score fixtures: {k} | {rev}')
    grouped=defaultdict(list)
    for k,r in canonical.items():
        league=k[0].upper();grouped[OUTPUT_ROOT/league/f'{k[1]}_{league}.csv'].append(r)
    log(SUMMARY_LOG,f'ACCOUNTING | dirty_files={len(files)} | source_rows={source_rows} | unique_scores={len(canonical)} | duplicate_rows_collapsed={duplicates} | fallback_matches={corrected} | missing_id_source_rows={missing}')
    if len(canonical)+duplicates!=source_rows:raise RuntimeError('Score accounting mismatch')
    return grouped

def main():
    ERROR_DIR.mkdir(parents=True,exist_ok=True);ERROR_LOG.write_text('',encoding='utf-8');SUMMARY_LOG.write_text('',encoding='utf-8')
    try:
        grouped=collect()
        # Validate all scores before modifying any generated CSV. Stale generated files
        # are not silently removed: their source provenance must be reviewed.
        stale=set(OUTPUT_ROOT.glob('*/*.csv'))-set(grouped)
        if stale: raise ValueError(f'Generated files without current canonical source: {sorted(map(str,stale))[:20]} | count={len(stale)}')
        for path,rows in sorted(grouped.items()): atomic(path,rows)
        log(SUMMARY_LOG,f'FILES WRITTEN: {len(grouped)}');log(SUMMARY_LOG,'STATUS: SUCCESS')
        print(f'Soccer game_id attachment complete. files={len(grouped)} rows={sum(map(len,grouped.values()))}')
    except Exception as e:
        log(ERROR_LOG,f'FATAL | {e}');log(SUMMARY_LOG,'STATUS: FAILED');raise

if __name__=='__main__': main()
