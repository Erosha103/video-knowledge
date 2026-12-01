# ЛР 5. Вычисления notebook. Запуск: python eda.py

from pathlib import Path
from itertools import combinations
from collections import Counter
from difflib import SequenceMatcher
from datetime import date
import hashlib, json, re, unicodedata, urllib.request, platform, html
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
try:
    from IPython.display import display, Markdown, HTML
except ImportError:
    def display(x): print(x)
    def Markdown(x): return x
    def HTML(x): return x

DATA_SNAPSHOT_COMMIT = '6c16802986e57ed07c7ea791627d58a2ca095fa8'
BASE_URL = f'https://raw.githubusercontent.com/Erosha103/video-knowledge/{DATA_SNAPSHOT_COMMIT}/labs/lab-05-eda/'
ROOT = Path.cwd()
# Скрипт запускается из своей папки; notebook использует текущую папку Jupyter.
if '__file__' in globals():
    ROOT = Path(__file__).resolve().parent
EXPECTED_HASHES = {'data/clean.jsonl': '6a3134bb5ad77211aed3b0ac93d82520f3065b2ec9e62aa3c23a0ab22220b7c4', 'data/exclusions.csv': '66e724ea5fc587b029630f31164d957720593f809cf929ad9c8dba879e8a6d11', 'data/raw.jsonl': '2456a8422cf24bb590669ca47eff217e135cf26beee784b5bd8bd52cf65e2658', 'data/split_manifest.csv': '14e89b0bdb08084f1438fa63a2e99059b9dc9b0987e698706d0f254ac48370d6', 'data/topics.json': '09946816f5549a51cc39307d949064c2ed9d2e6ff58865636b82f1e6bc35384e', 'provenance/data_card_lab4.md': '0bd65ade44a4ca86d713afbe2696c68b76c5f9aec051254fcce4e0286fa7b48b', 'provenance/schema_lab4.md': 'a69f89b8a30b5a519836f856dc4a1691cea3d8535a23f6b2d9705ce2c5b7bca2', 'provenance/sources_lab4.md': '67ecd6767578a52fc8a5db20f176219760d8209d2601929ea28e22190cd20443'}
for name, expected in EXPECTED_HASHES.items():
    p = ROOT / name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE_URL + name, timeout=60) as response:
            body = response.read()
        assert hashlib.sha256(body).hexdigest() == expected, f'Ошибка снимка: {name}'
        p.write_bytes(body)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == expected, f'Изменён входной файл: {name}'

RESULTS = ROOT/'results'; FIGURES = ROOT/'figures'
RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'figure.dpi':110, 'savefig.dpi':150, 'svg.hashsalt':'lab5-eda-v2'})
COLORS = ['#315c98','#23967f','#cc7a36','#8766ad']
CATS = ['Подготовка','Монтаж','Моушн-графика','Экспорт']
SPLITS = ['train','validation','test']

def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def table_md(df):
    def fmt(x): return str(x).replace('|','/').replace('\n',' ')
    return '| '+' | '.join(map(fmt,df.columns))+' |\n| '+ ' | '.join(['---']*len(df.columns))+' |\n' + '\n'.join('| '+' | '.join(map(fmt,row))+' |' for row in df.itertuples(index=False,name=None))

def text_of(r):
    return ' '.join(unicodedata.normalize('NFC',r['title']+'\n'+r['description']).casefold().split())

def sha_text(r): return hashlib.sha256(text_of(r).encode('utf-8')).hexdigest()

def savefig(fig, name):
    fig.savefig(FIGURES/(name+'.svg'), bbox_inches='tight', metadata={'Date':None})
    fig.savefig(FIGURES/(name+'.png'), bbox_inches='tight')
    if "inline" in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)

raw_records=[json.loads(s) for s in (ROOT/'data/raw.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
clean_records=[json.loads(s) for s in (ROOT/'data/clean.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
raw=pd.DataFrame(raw_records); clean=pd.DataFrame(clean_records)
assert len(raw)==54 and len(clean)==48
environment={'python':platform.python_version(), 'numpy':np.__version__, 'pandas':pd.__version__, 'matplotlib':matplotlib.__version__}
print('Среда:',environment)
print(f'Снимки проверены: {len(EXPECTED_HASHES)}. Raw: {len(raw)}, clean: {len(clean)}.')

seen=set(); rebuilt=[]; excluded=[]
for r in raw_records:
    assert r['content_sha256']==sha_text(r), r['card_id']
    reason=None
    if r['rights_status']!='demo_allowed': reason='unknown_rights'
    elif any(not isinstance(r.get(f),str) or not r[f].strip() for f in ['title','description']): reason='missing_text'
    elif sha_text(r) in seen: reason='duplicate_text'
    if reason:
        excluded.append({k:r[k] for k in ['card_id','source_id']} | {'reason':reason})
    else:
        rebuilt.append(r); seen.add(sha_text(r))
assert rebuilt==clean_records, 'Очистка не совпала со снимком ЛР 4'
exclusions=pd.DataFrame(excluded)
pd.testing.assert_frame_equal(exclusions,pd.read_csv(ROOT/'data/exclusions.csv'))
manifest_cols=['card_id','source_group','category_gold','split','content_sha256']
pd.testing.assert_frame_equal(clean[manifest_cols],pd.read_csv(ROOT/'data/split_manifest.csv'))
exclusions.to_csv(RESULTS/'exclusions_recomputed.csv',index=False)
display(exclusions)

required=['card_id','title','description','tags','category_gold','source_id','source_url','source_group',
          'variant','split','language','synthetic','author_group','rights_status','license',
          'distribution_scope','annotation_status','created_at','dataset_version','control_case','content_sha256']
string_fields=[f for f in required if f not in ['tags','variant','synthetic','control_case']]

# Значения взяты из схемы ЛР 4, а не подобраны по результату анализа.
domains={
    'category_gold':set(CATS), 'split':set(SPLITS),
    'source_id':{'S01','S02'}, 'language':{'ru'},
    'author_group':{'single_ai_assisted_study_set'},
    'rights_status':{'demo_allowed','unknown'}, 'license':{'no_open_license'},
    'distribution_scope':{'educational_bundle_only'},
    'annotation_status':{'draft_constructed'}, 'dataset_version':{'1.1'},
}
def empty_value(v):
    return v is None or (isinstance(v,str) and not v.strip()) or (isinstance(v,list) and not v)

def type_ok(field,value):
    if field in string_fields: return isinstance(value,str)
    if field=='tags': return isinstance(value,list) and all(isinstance(t,str) and t.strip() for t in value)
    if field=='variant': return type(value) is int
    return type(value) is bool

def field_errors(r, clean_scope=False):
    bad=[]
    for f in required:
        v=r.get(f)
        if f not in r or empty_value(v):
            bad.append((f,'missing')); continue
        if not type_ok(f,v):
            bad.append((f,'type')); continue
        if f in domains and v not in domains[f]: bad.append((f,'value'))
    if type(r.get('variant')) is int and r['variant'] not in [1,2,3]: bad.append(('variant','value'))
    for f,pattern in [('card_id',r'(?:VK(?:00[1-9]|0[1-3][0-9]|04[0-8])|CONTROL_(?:DUP_[1-3]|RIGHTS_[12]|EMPTY))'),
                      ('source_group',r'G(?:0[1-9]|1[0-6])'),('content_sha256',r'[0-9a-f]{64}')]:
        v=r.get(f)
        if isinstance(v,str) and v.strip() and not re.fullmatch(pattern,v): bad.append((f,'format'))
    try:
        if date.fromisoformat(r['created_at']).isoformat()!=r['created_at']: bad.append(('created_at','format'))
    except (ValueError,KeyError,TypeError): bad.append(('created_at','format'))
    expected_url={'S01':'generated:data/topics.json','S02':'generated:prepare_data.py'}.get(r.get('source_id'))
    if expected_url is not None and r.get('source_url')!=expected_url: bad.append(('source_url','relation'))
    if r.get('synthetic') is not True: bad.append(('synthetic','value'))
    if clean_scope:
        if r.get('rights_status')!='demo_allowed': bad.append(('rights_status','clean_rule'))
        if r.get('control_case') is not False: bad.append(('control_case','clean_rule'))
        if r.get('source_id')!='S01': bad.append(('source_id','clean_rule'))
        if not isinstance(r.get('card_id'),str) or not r['card_id'].startswith('VK'): bad.append(('card_id','clean_rule'))
    return bad

field_profile_rows=[]; schema_issues=[]
for scope,records in [('raw',raw_records),('clean',clean_records)]:
    all_issues=[(r['card_id'],f,kind) for r in records for f,kind in field_errors(r,scope=='clean')]
    for cid,f,kind in all_issues: schema_issues.append({'scope':scope,'card_id':cid,'field':f,'issue':kind})
    for field in required:
        field_profile_rows.append({'scope':scope,'field':field,'records':len(records),
            'absent':sum(field not in r for r in records),
            'null':sum(field in r and r[field] is None for r in records),
            'empty':sum(field in r and r[field] is not None and empty_value(r[field]) for r in records),
            'wrong_type':sum(field in r and r[field] is not None and not type_ok(field,r[field]) for r in records),
            'invalid_value_or_format':sum(f==field and kind not in ['missing','type'] for _,f,kind in all_issues)})
field_profile=pd.DataFrame(field_profile_rows)
field_profile.to_csv(RESULTS/'field_quality_profile.csv',index=False)
pd.DataFrame(schema_issues,columns=['scope','card_id','field','issue']).to_csv(RESULTS/'schema_issues.csv',index=False)
format_errors={r['card_id']:field_errors(r,True) for r in clean_records if field_errors(r,True)}
display(Markdown('### Проверки каждого обязательного поля\n\n'+table_md(field_profile)))
print('Нарушения схемы raw:',[r for r in schema_issues if r['scope']=='raw'])
assert {(r['card_id'],r['field'],r['issue']) for r in schema_issues if r['scope']=='raw'}=={('CONTROL_EMPTY','description','missing')}
# unknown допустим как значение raw, но исключается отдельным правилом допуска.
group_audit=clean.groupby('source_group').agg(cards=('card_id','size'),variants=('variant','nunique'),
    categories=('category_gold','nunique'),splits=('split','nunique')).reset_index()
group_audit['valid']=(group_audit.cards==3)&(group_audit.variants==3)&(group_audit.categories==1)&(group_audit.splits==1)
group_audit.to_csv(RESULTS/'group_quality.csv',index=False)
assert group_audit.valid.all()
assert all(set(r)==set(required) for r in raw_records+clean_records)
hash_mismatches=sum(r['content_sha256']!=sha_text(r) for r in raw_records+clean_records)
manifest_mismatches=int((clean[manifest_cols].astype(str)!=pd.read_csv(ROOT/'data/split_manifest.csv').astype(str)).any(axis=1).sum())
assert hash_mismatches==manifest_mismatches==0

overlaps=[]
for a,b in combinations(SPLITS,2):
    row={'пара':a+'/'+b}
    for field in ['card_id','source_group','content_sha256','author_group','source_id']:
        row[field]=len(set(clean.loc[clean.split==a,field]) & set(clean.loc[clean.split==b,field]))
    overlaps.append(row)
overlap_df=pd.DataFrame(overlaps)
overlap_df.to_csv(RESULTS/'split_overlaps.csv',index=False)
display(overlap_df)
print('Ошибки форматов clean:',format_errors)
assert not format_errors
assert all(r[k]==0 for r in overlaps for k in ['card_id','source_group','content_sha256'])

coverage=clean.groupby('category_gold').agg(карточек=('card_id','size'),тем=('source_group','nunique')).reindex(CATS)
fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
for ax,col,unit in zip(axs,coverage.columns,['Карточек','Тематических групп']):
    bars=ax.barh(CATS,coverage[col],color=COLORS)
    ax.bar_label(bars,padding=4); ax.set_xlim(0,coverage[col].max()*1.3)
    ax.set_xlabel(unit); ax.set_title(f'Clean: {coverage[col].sum()} {unit.lower()}'); ax.invert_yaxis()
fig.suptitle('1. Баланс категорий не равен разнообразию источников')
savefig(fig,'01_coverage')
display(coverage)

for df in [raw,clean]:
    df['text']=df.apply(lambda r:text_of(r),axis=1)
    df['n_chars']=df.text.str.len(); df['n_words']=df.text.str.split().str.len()
q1,q3=clean.loc[clean.split=='train','n_chars'].quantile([.25,.75])
low,high=q1-1.5*(q3-q1),q3+1.5*(q3-q1)
for df in [raw,clean]: df['length_flag']=(df.n_chars<low)|(df.n_chars>high)
fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
for df,color,label in [(raw,COLORS[3],'raw, n=54'),(clean,COLORS[0],'clean, n=48')]:
    xs=np.sort(df.n_chars); axs[0].step(xs,np.arange(1,len(xs)+1)/len(xs),where='post',label=label,color=color)
axs[0].axvline(low,color='#b04a41',ls='--',label='IQR-границы train')
axs[0].axvline(high,color='#b04a41',ls='--')
axs[0].set(xlabel='Символов в title + description',ylabel='Накопленная доля карточек',ylim=(0,1.04))
axs[0].legend(fontsize=8)
axs[1].boxplot([clean.loc[clean.split==s,'n_words'] for s in SPLITS],tick_labels=[f'{s}\nn={sum(clean.split==s)}' for s in SPLITS])
axs[1].set(xlabel='Выборка clean',ylabel='Слов в title + description')
fig.suptitle('2. Длины текстов: короткий ввод требует проверки, а не автоматического удаления')
savefig(fig,'02_lengths')
length_examples=raw.loc[raw.length_flag,['card_id','split','n_chars','n_words','control_case']]
display(length_examples)
print(f'IQR-границы train: {low:.2f} .. {high:.2f}. Диапазон clean: {clean.n_chars.min()} .. {clean.n_chars.max()}.')

class_split=pd.crosstab(clean.category_gold,clean.split).reindex(index=CATS,columns=SPLITS,fill_value=0)
group_split=pd.crosstab(clean.source_group,clean.split).reindex(columns=SPLITS,fill_value=0)
def heatmap(ax,df,title,cmap='Blues',vmax=None):
    ax.imshow(df.to_numpy(),cmap=cmap,aspect='auto',vmin=0,vmax=vmax)
    ax.set_xticks(range(len(df.columns)),df.columns)
    ax.set_yticks(range(len(df.index)),df.index)
    for i in range(len(df.index)):
        for j in range(len(df.columns)):
            ax.text(j,i,str(df.iloc[i,j]),ha='center',va='center',color='#111111',
                    bbox={'facecolor':'white','alpha':.72,'edgecolor':'none','pad':1})
    ax.set_title(title)
fig,axs=plt.subplots(1,2,figsize=(11,6.5),layout='constrained',gridspec_kw={'width_ratios':[1.2,1]})
heatmap(axs[0],class_split,'Карточек: train 24 / validation 12 / test 12')
heatmap(axs[1],group_split,'16 тем: каждая ровно в одном split')
fig.suptitle('3. Варианты одной темы не распределены по разным выборкам')
savefig(fig,'03_splits')

def flags(df):
    return [int(df.apply(lambda r:any(not isinstance(r.get(f),str) or not r.get(f,'').strip() for f in ['title','description']),axis=1).sum()),
            int(df.content_sha256.duplicated().sum()),int((df.rights_status!='demo_allowed').sum())]
raw_flags=flags(raw); clean_flags=flags(clean)
fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
x=np.arange(3)
for delta,values,label,color in [(-.18,raw_flags,'raw, n=54',COLORS[3]),(.18,clean_flags,'clean, n=48',COLORS[0])]:
    bars=axs[0].bar(x+delta,values,.35,label=label,color=color); axs[0].bar_label(bars,padding=3)
axs[0].set_xticks(x,['Пустой текст','Повтор текста','Допуск unknown']); axs[0].set_ylabel('Записей с флагом')
axs[0].set_ylim(0,4); axs[0].legend(fontsize=9)
reasons=exclusions.reason.value_counts().reindex(['duplicate_text','unknown_rights','missing_text'])
bars=axs[1].barh(['Повтор','Неизвестный допуск','Нет текста'],reasons,color=COLORS[:3]); axs[1].bar_label(bars,padding=4)
axs[1].set(xlabel='Исключённых записей (всего 6)',xlim=(0,4))
fig.suptitle('4. Все шесть дефектов введены намеренно; это проверка фильтра')
savefig(fig,'04_quality')

pair_rows=[]
for a,b in combinations(clean_records,2):
    ta,tb=text_of(a),text_of(b)
    ratio=max(SequenceMatcher(None,ta,tb,autojunk=False).ratio(),SequenceMatcher(None,tb,ta,autojunk=False).ratio())
    pair_rows.append({'card_a':a['card_id'],'card_b':b['card_id'],'split_a':a['split'],'split_b':b['split'],
                      'same_group':a['source_group']==b['source_group'],'cross_split':a['split']!=b['split'],'ratio':ratio})
pairs=pd.DataFrame(pair_rows)
cross=pairs.loc[pairs.cross_split].sort_values(['ratio','card_a','card_b'],ascending=[False,True,True])
within=pairs.loc[pairs.same_group]
pairs.to_csv(RESULTS/'text_similarity_all_pairs.csv',index=False)
cross.head(10).to_csv(RESULTS/'similarity_top10_cross_split.csv',index=False)
fig,ax=plt.subplots(figsize=(10.8,4.4),layout='constrained')
for values,label,color in [(within.ratio,'Внутри темы',COLORS[1]),(cross.ratio,'Между split',COLORS[0])]:
    xs=np.sort(values); ax.step(xs,np.arange(1,len(xs)+1)/len(xs),where='post',color=color,label=f'{label}: {len(xs)} пар')
ax.axvline(.85,color='#b04a41',ls='--',label='Порог просмотра 0,85')
ax.set(xlabel='Симметричный максимум SequenceMatcher, от 0 до 1',ylabel='Накопленная доля пар',xlim=(0,1),ylim=(0,1.04))
ax.legend(loc='lower right'); ax.set_title('5. Проверка близких текстов помогает искать повторы, но не доказывает их отсутствие')
savefig(fig,'05_similarity')
display(cross.head(10))
print(f'Максимум между split: {cross.ratio.max():.6f}; пар >=0.85: {sum(cross.ratio>=.85)}')

clean['id_number']=clean.card_id.str.extract(r'VK(\d+)')[0].astype(int)
clean['id_band']=pd.cut(clean.id_number,bins=[0,12,24,36,48],labels=['VK001-012','VK013-024','VK025-036','VK037-048'])
proxy=pd.crosstab(clean.id_band,clean.category_gold).reindex(columns=CATS,fill_value=0)
proxy_purity=float(proxy.max(axis=1).sum()/proxy.to_numpy().sum())
fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
heatmap(ax,proxy,'6. Номера карточек полностью связаны с категорией',cmap='Oranges')
ax.set(xlabel='Заданная категория',ylabel='Диапазон ID, служебное поле')
savefig(fig,'06_proxy')
MODEL_INPUT_FIELDS=['title','description']
X=clean[MODEL_INPUT_FIELDS].copy(); y=clean['category_gold'].copy()
assert list(X.columns)==['title','description']
print(f'Условная чистота диапазонов ID: {proxy_purity:.2f}. Это НЕ точность модели.')
print('Разрешённые поля X:',list(X.columns))

by_id={r['card_id']:r for r in raw_records}
example_notes={
 'VK001':'Подготовка: нужно определить аудиторию и цель до монтажа.',
 'VK013':'Монтаж: речь начинается до смены изображения, это работа со стыком сцен.',
 'VK025':'Моушн-графика: точка опоры управляет вращением графического объекта.',
 'VK037':'Экспорт: проверяется частота кадров готового файла.',
 'CONTROL_DUP_1':'Точный дубль VK001: другой ID, тот же нормализованный текст и хеш.',
 'CONTROL_DUP_2':'Точный дубль VK013: исключён по содержанию, а не по ID.',
 'CONTROL_DUP_3':'Точный дубль VK025: намеренная проверка фильтра.',
 'CONTROL_RIGHTS_1':'Искусственно задан unknown: текст есть, внутреннего допуска нет.',
 'CONTROL_RIGHTS_2':'Второй контроль unknown: не является реальным спором о чужих правах.',
 'CONTROL_EMPTY':'Пустое описание: вход неполон, исключён с журналом.',
}
for cid in clean.loc[clean.length_flag,'card_id']:
    example_notes.setdefault(cid,'Выброс по длине train-IQR. Полный текст остаётся пригодной инструкцией; удалять только за длину оснований нет.')
top=cross.iloc[0]
for cid in [top.card_a,top.card_b]:
    example_notes[cid]=example_notes.get(cid,'')+' Самая близкая пара между split: '+top.card_a+' / '+top.card_b+'.'
review=[]
for cid,note in example_notes.items():
    r=by_id[cid]
    reason=exclusions.loc[exclusions.card_id==cid,'reason'].tolist()
    row={'card_id':cid,'category':r['category_gold'],'split':r['split'],'title':r['title'],
         'description':r['description'],'rights':r['rights_status'],'hash':sha_text(r),
         'result':reason[0] if reason else 'сохранена','interpretation':note,
         'source_group':r['source_group'],'n_chars':len(text_of(r)),
         'length_flag':bool(len(text_of(r))<low or len(text_of(r))>high)}
    review.append(row)
    display(HTML('<div style="border:1px solid #bbb;padding:12px;margin:10px 0">'
        +'<b>'+html.escape(cid+' | '+r['category_gold']+' | '+row['result'])+'</b>'
        +'<p>'+html.escape(f"split={r['split']}; группа={r['source_group']}; символов={row['n_chars']}; IQR-флаг={row['length_flag']}")+'</p>'
        +'<p><b>'+html.escape(r['title'])+'</b></p><p>'+html.escape(r['description'] or '[ПУСТОЕ ОПИСАНИЕ]')+'</p>'
        +'<p>'+html.escape(note)+'</p></div>'))
pd.DataFrame(review).to_csv(RESULTS/'example_review.csv',index=False)
write_json(RESULTS/'example_review.json',review)
display(Markdown(f'Ближайшая пара: **{top.card_a} / {top.card_b}**, коэффициент **{top.ratio:.6f}**. '
                 'В этих текстах речь о разных проверках готового файла: плавности движения и звуке. '
                 'Общая конструкция инструкции похожа, но оснований объявлять их точными дублями нет. '
                 'Это мой предварительный разбор, не независимая экспертная разметка.'))

checks=[]
def check(name,scope,result,status,decision):
    checks.append({'Проверка':name,'Совокупность':scope,'Факт':str(result),'Статус':status,'Решение':decision})
check('Объём и повторная очистка','raw / clean',f'{len(raw)} / {len(clean)}; побайтовый снимок и состав совпали','ПРОЙДЕНО','Версия данных 1.1 сохранена')
check('Отсутствие/пустота title, description','raw / clean',f'{raw_flags[0]} / {clean_flags[0]}','КОНТРОЛЬ','CONTROL_EMPTY исключён; причина в журнале')
check('Повторы ID','raw / clean',f'{raw.card_id.duplicated().sum()} / {clean.card_id.duplicated().sum()}','ПРОЙДЕНО','Проверять отдельно от дублей содержания')
check('Повторы нормализованного входа','raw / clean',f'{raw_flags[1]} / {clean_flags[1]}','КОНТРОЛЬ','Три дубля исключены, оригиналы сохранены')
check('Неизвестный допуск','raw / clean',f'{raw_flags[2]} / {clean_flags[2]}','КОНТРОЛЬ','Две контрольные записи исключены')
check('Обязательные поля, типы, enum, даты, версия','clean 48',len(format_errors),'ПРОЙДЕНО','Не принимать неверную структуру и форматы')
check('Согласованность хешей и split_manifest','raw 54 / clean 48',f'хеши: {hash_mismatches}; manifest: {manifest_mismatches}','ПРОЙДЕНО','Входные файлы защищены SHA-256')
check('Баланс и независимые темы','clean 48','; '.join(f'{c}: {int(coverage.loc[c,"карточек"])} карточек / {int(coverage.loc[c,"тем"])} темы' for c in CATS),'ОГРАНИЧЕНИЕ','Расширить реальные темы, не только варианты')
check('Выбросы длины train-IQR','raw / clean',f'{int(raw.length_flag.sum())} / {int(clean.length_flag.sum())}; границы {low:.2f}-{high:.2f}','ПРОСМОТР','Чистые выбросы просмотрены; автоматического удаления нет')
for field in ['card_id','source_group','content_sha256']:
    check('Пересечение '+field,'три пары split',f'максимум {max(r[field] for r in overlaps)}','ПРОЙДЕНО','Сохранить тематическое разделение')
check('Близость текстов между split',f'{len(cross)} пар',f'max={cross.ratio.max():.6f}; >=0.85: {int(sum(cross.ratio>=.85))}','ПРОСМОТР','Смотреть кандидатов, не считать семантической гарантией')
check('Повтор author_group','три пары split','; '.join(f'{r["пара"]}: {r["author_group"]}' for r in overlaps),'ОГРАНИЧЕНИЕ','Нужны новые реальные авторы; независимость не подтверждена')
check('Повтор source_id','три пары split','; '.join(f'{r["пара"]}: {r["source_id"]}' for r in overlaps),'ОГРАНИЧЕНИЕ','Нужны независимые источники')
check('Proxy: диапазон ID и категория','clean 48',f'условная чистота {proxy_purity:.2f}','РИСК','В X только title и description; исключить метаданные')
check('Папки классов, имена файлов, серии','два JSONL, текстовые карточки','общие файлы; серий кадров нет','ПРОЙДЕНО','Пути не подавать модели; source_group проверен')
check('Синтетическое происхождение','clean 48',f'{int(clean.synthetic.sum())}/48','ОГРАНИЧЕНИЕ','Не заявлять качество на реальных клиентах')
check('Независимая проверка меток','clean 48',dict(Counter(clean.annotation_status)),'ОГРАНИЧЕНИЕ','category_gold пока черновая; нужен пилот разметки')
check('Язык, период, разнообразие','clean 48',f'языки: {sorted(clean.language.unique())}; даты: {sorted(clean.created_at.unique())}; авторских групп: {clean.author_group.nunique()}','ОГРАНИЧЕНИЕ','Добавить реальные стили, периоды и сложные случаи')
check('Лицензия и границы распространения','clean 48',str({f:sorted(clean[f].unique()) for f in ['rights_status','license','distribution_scope']}),'ОГРАНИЧЕНИЕ','Учебный просмотр, открытая лицензия не объявлена')
check('Разрешения/повреждения изображений','все записи','нет изображений или видео','НЕ ПРИМЕНИМО','Не выдумывать размеры и качество медиа; смотреть полный текст')
missing_clean=int(field_profile.loc[field_profile.scope=='clean',['absent','null','empty']].to_numpy().sum())
check('Пропуски по каждому из 21 поля','raw 54 / clean 48',
      f'clean: {missing_clean}; raw: пустое description={int(field_profile.query("scope == 'raw' and field == 'description'")["empty"].sum())}',
      'ПРОЙДЕНО','Полный профиль и нарушения сохранены в field_quality_profile.csv и schema_issues.csv')
check('Согласованность вариантов внутри темы','16 тематических групп',
      f'проблемных групп: {int((~group_audit.valid).sum())}', 'ПРОЙДЕНО',
      'В группе три разных variant, одна категория и один split')
technical_ready=not format_errors and not missing_clean and hash_mismatches==manifest_mismatches==0 and bool(group_audit.valid.all())
independent_ready=False  # нет новых авторов, реальных данных и независимой проверки меток
check('Готовность к техническому пилоту / независимой оценке','clean 48',
      f'{technical_ready} / {independent_ready}', 'ОГРАНИЧЕНИЕ',
      'Допустима проверка процедуры; до независимой оценки нужны новые источники и проверка меток')
quality=pd.DataFrame(checks)
quality.to_csv(RESULTS/'quality_checks.csv',index=False)
display(Markdown(table_md(quality)))
summary={'analysis_date':'2026-12-01','dataset_version':'1.1','data_card_revision':'2.1','data_snapshot_commit':DATA_SNAPSHOT_COMMIT,
         'technical_pilot_ready':technical_ready,'independent_evaluation_ready':independent_ready,'raw':len(raw),'clean':len(clean),
         'source_groups':int(clean.source_group.nunique()),'class_counts':{c:int((clean.category_gold==c).sum()) for c in CATS},
         'exclusions':{k:int(v) for k,v in exclusions.reason.value_counts().items()},'split_overlaps':overlaps,
         'length_train_iqr_bounds':[low,high],'clean_length_flags':int(clean.length_flag.sum()),
         'cross_split_pairs':len(cross),'max_cross_split_similarity':float(cross.ratio.max()),
         'top_pair':[top.card_a,top.card_b],'proxy_id_band_purity':proxy_purity,
         'input_fields':MODEL_INPUT_FIELDS,'model_trained':False,'independent_human_annotation':False,
         'environment':environment,'input_sha256':EXPECTED_HASHES}
write_json(RESULTS/'eda_summary.json',summary)
(ROOT/'quality_review.md').write_text('# Проверки качества и решения\n\n'+table_md(quality)+'\n\nПолные примеры: results/example_review.csv и выводы notebook. Все шесть исключений - намеренные контрольные дефекты. Нули технических ошибок не подтверждают качество черновых меток.\n',encoding='utf-8')

data_card=f"""# Data Card 2.1. Карточки видеопроизводства после EDA

## Назначение
Я готовлю классификацию карточек системы управления знаниями для видео и моушн-графики. Объект - текстовая инструкция. Вход модели: только title и description. Цель: одна из четырёх категорий - Подготовка, Монтаж, Моушн-графика, Экспорт. ID, теги, группы, источник, split, хеш и категория не входят в X. На этом этапе модель не обучалась; план следующего этапа - DummyClassifier, TF-IDF + LogisticRegression, TF-IDF + MultinomialNB, macro-F1 и показатели по классам.

## Версия и происхождение
Данные 1.1, тексты от 26.11.2026; снимок метаданных ЛР 4 от 01.12.2026. Паспорт обновлён 01.12.2026 до редакции 2.1 после повторного аудита. Тексты и split в ЛР 5 не изменены. Загрузка закреплена за commit {DATA_SNAPSHOT_COMMIT}, контрольные суммы восьми файлов проверяются до расчётов. Все 48 чистых карточек синтетические, подготовлены с помощью ИИ; S01, author_group=single_ai_assisted_study_set. Исходные формулировки сохранены в data/topics.json. Новая генерация при запуске не происходит. Шесть S02 - искусственные контрольные дефекты. Старые четыре карточки прототипа не импортированы; 400 реальных карточек из плана ЛР 2 пока не собраны. Подробности: provenance/sources_lab4.md и provenance/schema_lab4.md. Старый паспорт: provenance/data_card_lab4.md.

## Состав и разметка
Raw: {len(raw)}; clean: {len(clean)}. По 12 карточек на категорию, по четыре темы на категорию, всего 16 тем и три варианта на тему. Все тексты ru, созданы в один день. category_gold означает черновую метку, annotation_status=draft_constructed; независимой проверки человеком нет. Варианты тем не считаю независимыми источниками. Содержательный просмотр в EDA не заменяет экспертизу меток.

## Предобработка и выполненные проверки
Я повторил очистку: допуск, непустые title/description, повтор нормализованного входа. Нормализация NFC, casefold и схлопывание пробелов. Исключены 3 дубля, 2 unknown и 1 пустое описание; все шесть были добавлены намеренно. Журнал: data/exclusions.csv и results/exclusions_recomputed.csv, результаты совпали. Доли этих дефектов не оценивают реальную загрязнённость базы. Clean: 0 повторов ID и входных хешей, 0 некорректных обязательных полей/форматов. Снимки проверяются SHA-256 перед запуском. Полная таблица: results/quality_checks.csv и quality_review.md. Дополнительно вычислен профиль каждого из 21 обязательного поля для raw и clean, сохранены нарушения схемы и проверка согласованности 16 тем: results/field_quality_profile.csv, results/schema_issues.csv, results/group_quality.csv. unknown является допустимым значением raw, но запись не проходит фильтр допуска. В clean пропусков по всем полям: {missing_clean}.

## Выборки и утечки
Train 24 (8 тем, по 6 карточек класса), validation 12 (4 темы, по 3), test 12 (4 темы, по 3). Между каждой парой split: 0 общих ID, тем и точных входных хешей, но 1 общий источник и 1 общая авторская группа. Тематическое разделение сохранено, независимость по авторам и происхождению не подтверждена. Разделить единственный способ создания на независимых авторов перемешиванием нельзя. До появления новых источников я сохраняю split только для технического пилота; к независимой оценке набор пока не готов. Test уже просмотрен в аудите качества; будущие настройки по нему не подбираю, для внешней оценки нужен новый реальный holdout.

Проверены все 1128 пар clean, включая {len(cross)} межвыборочных. Скрининг - max двух направлений SequenceMatcher с autojunk=False, не семантическая метрика. Между split max={cross.ratio.max():.6f}, пар >=0.85: {int(sum(cross.ratio>=.85))}. Пара {top.card_a}/{top.card_b} просмотрена полностью: разные проверки итогового файла, движения и звука. Отсутствие пороговых пар не гарантирует отсутствия смысловой утечки. При подтверждённой утечке нужно объединить группы, изменить версию split и оценивать заново.

Найден proxy: диапазон card_id полностью совпадает с категорией (чистота {proxy_purity:.2f}, не точность классификатора). Номер темы и теги тоже потенциальные подсказки. Решение: белый список двух полей X, метаданные только для аудита. Имена общих JSONL и пути модель не получает. Серий кадров нет.

## Длины и примеры
Границы IQR только по train: {low:.2f}-{high:.2f} символа. Clean: {clean.n_chars.min()}-{clean.n_chars.max()}, отмечено {int(clean.length_flag.sum())} чистых карточек. После просмотра они сохранены; длина не стала автоматическим фильтром. Полные типичные, контрольные и пограничные примеры: results/example_review.csv/json и notebook. Изображений и видео нет, поэтому разрешения, размытие и водяные знаки не оцениваются.

## Права, ресурсы, доступ
Внутренний статус clean demo_allowed разрешает учебный комплект для просмотра преподавателем. distribution_scope=educational_bundle_only, license=no_open_license: открытая лицензия на дальнейшее использование не объявлена. Контрольные unknown заданы искусственно и исключены. Клиентские архивы, персональные данные и внешние медиа в набор не загружались.
Повторный анализ: Python 3.12, numpy 2.3.5, pandas 2.2.3, matplotlib 3.10.7, CPU; GPU и платные API не нужны. Интернет нужен только для загрузки отсутствующих снимков. Окружение и контрольные суммы сохранены в results/eda_summary.json.

## Ограничения, риски и следующий шаг
Баланс искусственный; тест маленький; все формулировки аккуратные и получены одним способом. Нет реального распределения языков, жанров и платформ, заметок разных авторов, истории изменений. Не хватает цветокоррекции, сложной 3D-графики, длинных документальных и командных проектов, доступности видео. По этому набору нельзя заявлять практическую точность, экономию времени или полезность для клиентов.
Следующий шаг - пилот инструкции разметки и независимая проверка категорий, включая спорные случаи. Затем собрать реальные разрешённые карточки разных авторов/проектов, проверить новые группы и выделить независимую контрольную выборку. Роли аналитика, разметчика и ML-разработчика из ЛР 2 пока плановые, фактическую независимую разметку я не заявляю. После изменения текста, меток, допуска, групп или split обновлю версию и повторю аудит. Сейчас я отвечаю за сохранность учебного снимка и журналов.
"""
(ROOT/'data_card_update.md').write_text(data_card,encoding='utf-8')
display(Markdown(data_card))

# Проверяю сдаваемые артефакты, а не только наличие разделов в тексте.
figure_names=['01_coverage','02_lengths','03_splits','04_quality','05_similarity','06_proxy']
assert all((FIGURES/(name+'.svg')).stat().st_size>1000 for name in figure_names)
assert len(pairs)==len(clean)*(len(clean)-1)//2 and len(cross)==720
assert set(exclusions.card_id)=={r['card_id'] for r in raw_records if r['control_case']}
assert set(exclusions.card_id)<=set(example_notes)
assert set(clean.loc[clean.length_flag,'card_id'])<=set(example_notes)
assert {r['category'] for r in review if r['card_id'] in ['VK001','VK013','VK025','VK037']}==set(CATS)
assert len(field_profile)==2*len(required)==42 and missing_clean==0
assert set(X.columns)=={'title','description'} and 'category_gold' not in X
assert technical_ready and not independent_ready
artifact_checks={
    'requirements_reviewed':6,'eda_questions':7,'figures':len(figure_names),
    'quality_checks':len(quality),'field_profile_rows':len(field_profile),
    'raw_issues':[r for r in schema_issues if r['scope']=='raw'],
    'all_control_cases_shown':True,'all_clean_length_flags_shown':True,
    'all_cross_split_pairs_screened':True,'data_unchanged_from_lab4':True,
    'technical_pilot_ready':technical_ready,'independent_evaluation_ready':independent_ready,
    'human_labels_verified':False,'model_trained':False,
    'snapshot_commit':DATA_SNAPSHOT_COMMIT,
}
write_json(RESULTS/'submission_self_check.json',artifact_checks)
display(Markdown('**Повторная самопроверка:** выполнены проверки файлов шести графиков, всех контрольных и пограничных примеров, профиля 21 поля и допустимого входа модели. Технический пилот возможен. Независимая оценка на реальных авторах пока невозможна.'))
