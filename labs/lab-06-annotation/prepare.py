"""ЛР 6: разметка, версия данных и TF-IDF только по train. Python 3.10+."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import csv
import hashlib
import json
import math
import re
import unicodedata

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()/'lab06_workspace'
CLASSES = ['Подготовка', 'Монтаж', 'Моушн-графика', 'Экспорт']


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True)+'\n' for r in rows), encoding='utf-8')


def write_csv(path, rows, fields=None):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def table(rows, fields=None):
    fields=fields or list(rows[0])
    def cell(value): return str(value).replace('|','/').replace('\n',' ')
    return '| '+' | '.join(fields)+' |\n| '+' | '.join(['---']*len(fields))+' |\n'+'\n'.join(
        '| '+' | '.join(cell(r.get(f,'')) for f in fields)+' |' for r in rows)


def text_hash(r):
    text=' '.join(unicodedata.normalize('NFC',r['title']+'\n'+r['description']).casefold().split())
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def clean_raw(raw):
    kept=[]; removed=[]; seen=set()
    for r in raw:
        reason=None
        if r.get('rights_status')!='demo_allowed': reason='unknown_rights'
        elif any(not isinstance(r.get(f),str) or not r[f].strip() for f in ['title','description']): reason='missing_text'
        elif text_hash(r) in seen: reason='duplicate_text'
        if reason:
            removed.append({'card_id':r['card_id'],'source_id':r['source_id'],'reason':reason})
        else:
            if r.get('content_sha256')!=text_hash(r): raise ValueError('Неверный хеш '+r['card_id'])
            kept.append(dict(r)); seen.add(text_hash(r))
    return kept,removed


def check_splits(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['rights_status']!='demo_allowed': raise ValueError('В clean нет допуска')
        if r['split'] not in ['train','validation','test']: raise ValueError('Неверный split')
        groups[r['source_group']].append(r)
    for group,items in groups.items():
        if len({r['split'] for r in items})!=1: raise ValueError('Группа пересекает split: '+group)
        if len(items)!=3 or {r['variant'] for r in items}!={1,2,3}: raise ValueError('Нарушены варианты: '+group)
        if len({r['category_gold'] for r in items})!=1: raise ValueError('В группе разные категории: '+group)
    overlaps=[]
    for a,b in combinations(['train','validation','test'],2):
        left=[r for r in rows if r['split']==a];right=[r for r in rows if r['split']==b]
        result={'splits':a+'/'+b}
        for field in ['card_id','source_group','content_sha256','author_group','source_id']:
            value=len({r[field] for r in left}&{r[field] for r in right})
            result[field]=value
            if field in ['card_id','source_group','content_sha256'] and value: raise ValueError('Пересечение '+field)
        overlaps.append(result)
    return overlaps


def validate_annotation(row, item, config, expected_version=None):
    for key in ['label','confidence','rule_id','evidence','rationale','annotator_id','annotator_type','guideline_version','annotation_date']:
        if not isinstance(row.get(key),str) or not row[key].strip(): raise ValueError('Не заполнено '+key)
    if row['label'] not in CLASSES+['спорный']: raise ValueError('Недопустимая метка')
    if row['confidence'] not in ['высокая','средняя','низкая']: raise ValueError('Неверная уверенность')
    if config['rule_to_label'].get(row['rule_id'])!=row['label']: raise ValueError('Метка не соответствует правилу')
    if row['evidence'] not in item['title']+'\n'+item['description']: raise ValueError('Цитата отсутствует в тексте')
    if row['guideline_version']!=(expected_version or config['guideline_version']): raise ValueError('Другая версия инструкции')
    if row['label']=='спорный' and row['confidence']!='низкая': raise ValueError('Для спорного нужна низкая уверенность')
    if row['confidence']=='низкая' and row['label']!='спорный': raise ValueError('Недостаточно оснований: нужна спорная метка')
    # Этот контроль проверил полноту обоснования, а не его смысловую истинность.


def agreement_report(left, right):
    """Доля совпадений и Cohen kappa по item_id; без утверждения о независимости."""
    a={r['item_id']:r['label'] for r in left}; b={r['item_id']:r['label'] for r in right}
    if len(a)!=len(left) or len(b)!=len(right) or not a or set(a)!=set(b):
        raise ValueError('Для согласия нужны одинаковые непустые уникальные ID')
    if any(label not in CLASSES+['спорный'] for label in list(a.values())+list(b.values())):
        raise ValueError('Недопустимая метка в расчёте согласия')
    n=len(a); matches=sum(a[k]==b[k] for k in a)
    ca=Counter(a.values()); cb=Counter(b.values())
    observed=matches/n
    expected=sum(ca[label]*cb[label] for label in CLASSES+['спорный'])/(n*n)
    kappa=(observed-expected)/(1-expected) if expected<1 else None
    return {'n':n,'matches':matches,'agreement':observed,'expected_agreement':expected,
            'cohen_kappa':kappa,'left_counts':dict(ca),'right_counts':dict(cb),
            'disagreements':[{'item_id':k,'initial_label':a[k],'review_label':b[k]}
                             for k in sorted(a) if a[k]!=b[k]]}


def tokens(r):
    text=unicodedata.normalize('NFC',r['title']+'\n'+r['description']).casefold()
    return re.findall(r'[^\W\d_]{2,}',text,flags=re.UNICODE)


def fit_vectorizer(train, preprocessing_version='1.0.1'):
    if not train or any(r['split']!='train' for r in train):
        raise ValueError('IDF разрешено обучать только на train')
    df=Counter()
    for r in train: df.update(set(tokens(r)))
    vocab=sorted(df);n=len(train)
    return {'fit_split':'train','n_documents':n,'input_fields':['title','description'],
            'vocabulary':vocab,'document_frequency':[df[t] for t in vocab],
            'idf':[math.log((1+n)/(1+df[t]))+1 for t in vocab],
            'train_card_ids':sorted(r['card_id'] for r in train),
            'token_pattern':r'[^\W\d_]{2,}','tf':'raw_count','norm':'l2','preprocessing_version':preprocessing_version}


def transform(rows, vectorizer):
    indices={word:i for i,word in enumerate(vectorizer['vocabulary'])};result=[]
    for r in rows:
        counts=Counter(tokens(r))
        values=sorted((indices[word],count*vectorizer['idf'][indices[word]]) for word,count in counts.items() if word in indices)
        norm=math.sqrt(sum(value*value for _,value in values))
        result.append({'card_id':r['card_id'],'split':r['split'],
                       'indices':[i for i,_ in values],'values':[v/norm for _,v in values] if norm else []})
    return result


def extract_human_form(path, participant, items, guideline_version):
    """Извлекает ответы из DOCX без изменения исходника, на стандартной библиотеке."""
    from zipfile import ZipFile
    from xml.etree import ElementTree as ET
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with ZipFile(path) as archive:
        body=ET.fromstring(archive.read('word/document.xml'))
    paragraphs=[''.join(t.text or '' for t in p.findall('.//w:t',ns))
                for p in body.findall('.//w:p',ns)]
    ids=[s.removeprefix('ID:').strip() for s in paragraphs if s.startswith('ID:')]
    tables=[]
    for table_node in body.findall('.//w:tbl',ns):
        values={}
        for row in table_node.findall('w:tr',ns):
            cells=row.findall('w:tc',ns)
            if len(cells)==2:
                text=[''.join(t.text or '' for t in c.findall('.//w:t',ns)).strip() for c in cells]
                values[text[0]]=text[1]
        if set(values)=={'Категория','Уверенность','Цитата из карточки','Обоснование'}:
            tables.append(values)
    if len(ids)!=len(tables) or len(ids)!=len(set(ids)) or set(ids)!=set(items):
        raise ValueError('Форма не соответствует полному пилоту: '+path.name)
    reverse={label:rule for rule,label in {'R0':'спорный','R1':'Подготовка','R2':'Монтаж','R3':'Моушн-графика','R4':'Экспорт'}.items()}
    rows=[]
    for item_id,values in zip(ids,tables):
        item=items[item_id]
        if item['title'] not in '\n'.join(paragraphs) or item['description'] not in paragraphs:
            raise ValueError('В форме изменён текст карточки: '+item_id)
        label=values['Категория'].strip()
        if label.casefold()=='спорный':label='спорный'
        rows.append({'item_id':item_id,'label':label,'confidence':values['Уверенность'].casefold(),
                     'rule_id':reverse.get(label,''),'evidence':values['Цитата из карточки'],
                     'rationale':values['Обоснование'],'annotator_id':participant['annotator_id'],
                     'annotator_type':'human','guideline_version':guideline_version,
                     'annotation_date':participant['annotation_date']})
    return rows


def resolve_pair(a, b, decision=None):
    """Совпадение допускает выпуск; конфликт сохраняется до отдельного разбора."""
    agreed=a['label']==b['label'] and a['label']!='спорный'
    if decision is not None:
        if decision['annotator_type']!='human':
            raise ValueError('Согласование должно быть записано человеком')
        label=decision['label'];reason=decision['rationale'];method='human_adjudication'
    elif agreed:
        label=a['label'];reason='Совпали две самостоятельные человеческие метки.';method='two_human_labels_agree'
    else:
        label='спорный';reason='Сохранены оба ответа; требуется разбор участниками.';method='pending_human_adjudication'
    return {'final_label':label,'human_verified':label!='спорный',
            'final_status':'human_pilot_confirmed' if label!='спорный' else 'withheld_ambiguous',
            'decision_method':method,'reason':reason}


def prepare(root=ROOT):
    root=Path(root)
    for folder in ['data','results','features']:(root/folder).mkdir(exist_ok=True)
    expected=json.loads((root/'input_hashes.json').read_text(encoding='utf-8'))
    for name,digest in expected.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Изменён вход: '+name)
    config=json.loads((root/'input/config.json').read_text(encoding='utf-8'))
    version=config['dataset_version'];parent=config['parent_dataset_version']
    guideline=config['guideline_version'];labels=config['label_version'];prep=config['preprocessing_version']
    for value in [version,parent,guideline,labels,prep]:
        if not isinstance(value,str) or not re.fullmatch(r'\d+\.\d+(?:\.\d+)?',value):
            raise ValueError('Неверный формат версии')
    raw=read_jsonl(root/'input/raw_v1_1.jsonl');clean,removed=clean_raw(raw)
    baseline=read_csv(root/'input/split_v1_1.csv');base={r['card_id']:r for r in baseline}
    if len(clean)!=len(base):raise ValueError('Не совпал состав исходного clean')
    for row in clean:
        if row['card_id'] not in base or any(str(row[k])!=str(base[row['card_id']][k]) for k in ['source_group','category_gold','split','content_sha256']):
            raise ValueError('Изменён исходный split или текст')
    check_splits(clean)
    byid={r['card_id']:r for r in clean}
    source_items=read_jsonl(root/'input/human_pilot_items.jsonl')
    items={r['item_id']:r for r in source_items}
    mapping_rows=read_csv(root/'input/human_pilot_mapping.csv')
    mapping={r['item_id']:r['card_id'] for r in mapping_rows}
    planned=config['human_pilot_card_ids']
    if len(items)!=len(source_items) or len(mapping)!=len(mapping_rows) or set(items)!=set(mapping) or len(planned)!=len(set(planned)) or set(planned)!=set(mapping.values()):
        raise ValueError('Пилот не соответствует заранее выбранным карточкам')
    selected=[byid[cid] for cid in planned if cid in byid]
    if len(selected)!=len(planned) or any(r['split']!='train' for r in selected):
        raise ValueError('Пилот вышел за train')
    for category in CLASSES:
        subset=[r for r in selected if r['category_gold']==category]
        if len(subset)!=3 or len({r['source_group'] for r in subset})!=2:
            raise ValueError('Нарушен план охвата пилота')
    examples=set(re.findall(r'VK\d{3}',(root/'annotation_guideline.md').read_text(encoding='utf-8')))
    if examples&set(planned) or not examples<={r['card_id'] for r in clean if r['split']=='train'}:
        raise ValueError('Примеры инструкции пересекаются с пилотом или вышли за train')
    for item_id,item in items.items():
        if any(item[f]!=byid[mapping[item_id]][f] for f in ['title','description']):
            raise ValueError('Изменён текст пилота')
    provenance=json.loads((root/'input/human_provenance.json').read_text(encoding='utf-8'))
    participants=provenance['participants']
    if len(participants)!=2 or len({p['annotator_id'] for p in participants})!=2:
        raise ValueError('Нужны два различных участника')
    if not provenance['declared_independent_human_annotation']:
        raise ValueError('Самостоятельность проходов не подтверждена участником проекта')
    passes=[]
    for person in participants:
        path=root/person['source_document']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=person['source_sha256']:
            raise ValueError('Изменён исходный DOCX')
        if person['annotation_date']<provenance['form_prepared_on']:
            raise ValueError('Дата разметки раньше подготовки бланка')
        answers=extract_human_form(path,person,items,guideline)
        for answer in answers:validate_annotation(answer,items[answer['item_id']],config)
        passes.append(answers)
    a={r['item_id']:r for r in passes[0]};b={r['item_id']:r for r in passes[1]}
    agreement=agreement_report(passes[0],passes[1])
    decisions=read_csv(root/'annotations/human_adjudication.csv')
    review={r['item_id']:r for r in decisions}
    if len(review)!=len(decisions) or not set(review)<=set(items):raise ValueError('Неверный список согласований')
    for item_id,decision in review.items():validate_annotation(decision,items[item_id],config)
    final=[];journal=[];blocked_groups=set()
    for item in source_items:
        item_id=item['item_id'];cid=mapping[item_id]
        result=resolve_pair(a[item_id],b[item_id],review.get(item_id))
        row={'item_id':item_id,'card_id':cid,'label_a':a[item_id]['label'],'label_b':b[item_id]['label'],
             **result,'guideline_version':guideline,'label_version':labels}
        final.append(row)
        if result['final_label']=='спорный' or result['final_label']!=byid[cid]['category_gold']:
            blocked_groups.add(byid[cid]['source_group'])
        journal.append({**row,'rationale_a':a[item_id]['rationale'],'rationale_b':b[item_id]['rationale'],
                        'reviewer':review[item_id]['annotator_id'] if item_id in review else ' / '.join(p['annotator_id'] for p in participants),
                        'reviewer_type':'human','date':config['prepared_on']})
    quarantine=[{'card_id':r['card_id'],'source_group':r['source_group'],'split':r['split'],
                 'reason':'unresolved_or_changed_human_label','action':'review_all_group_variants_before_release'}
                for r in clean if r['source_group'] in blocked_groups]
    clean=[r for r in clean if r['source_group'] not in blocked_groups]
    accepted={r['card_id']:r for r in final if r['human_verified'] and byid[r['card_id']]['source_group'] not in blocked_groups}
    for row in clean:
        label=accepted.get(row['card_id'])
        row.update(dataset_version=version,parent_dataset_version=parent,source_dataset_version='1.1',
                   guideline_version=guideline,label_version=labels,preprocessing_version=prep,
                   reviewed_in_pilot=bool(label),human_verified=bool(label),
                   review_status='human_double_annotated' if label else 'not_double_annotated',
                   label_origin='human_double_annotation' if label else 'draft_constructed',
                   annotation_status='human_pilot_confirmed' if label else 'draft_constructed')
        if label:row['category_gold']=label['final_label']
    overlaps=check_splits(clean)
    write_csv(root/'annotations/pilot_initial.csv',passes[0]+passes[1])
    write_csv(root/'annotations/Eroshenkov_Artem_LR6_initial.csv',passes[0])
    write_csv(root/'annotations/Zhukov_Maksim_LR6_initial.csv',passes[1])
    write_csv(root/'annotations/pilot_final.csv',final)
    write_csv(root/'annotations/decision_log.csv',journal)
    write_csv(root/'annotations/quarantine.csv',quarantine,['card_id','source_group','split','reason','action'])
    write_csv(root/'results/human_disagreements.csv',agreement['disagreements'],['item_id','initial_label','review_label'])
    write_jsonl(root/'data/raw.jsonl',[dict(r,dataset_version=version,parent_dataset_version=parent,source_dataset_version='1.1') for r in raw])
    write_jsonl(root/'data/clean.jsonl',clean);write_csv(root/'data/exclusions.csv',removed)
    write_csv(root/'data/split_manifest.csv',[{k:r[k] for k in ['card_id','source_group','category_gold','split','content_sha256','review_status','human_verified']} for r in clean])
    train=[r for r in clean if r['split']=='train'];vectorizer=fit_vectorizer(train,prep)
    write_json(root/'data/vectorizer.json',vectorizer)
    split_stats=[]
    for split in ['train','validation','test']:
        subset=[r for r in clean if r['split']==split];vectors=transform(subset,vectorizer)
        write_jsonl(root/f'features/{split}.jsonl',vectors)
        write_csv(root/f'data/labels_{split}.csv',[{k:r[k] for k in ['card_id','category_gold','source_group','review_status','human_verified']} for r in subset])
        split_stats.append({'split':split,'cards':len(subset),'groups':len({r['source_group'] for r in subset}),
                            'pilot_checked':sum(r['human_verified'] for r in subset),'empty_feature_vectors':sum(not r['indices'] for r in vectors)})
    boundaries={r['item_id']:r for r in json.loads((root/'input/boundary_cases.json').read_text(encoding='utf-8'))}
    boundary_answers=read_csv(root/'annotations/boundary_review.csv');boundary=[]
    if len(boundary_answers)!=len(boundaries) or len({r['item_id'] for r in boundary_answers})!=len(boundaries):
        raise ValueError('Неполный или повторный контроль границ')
    for answer in boundary_answers:
        item=boundaries[answer['item_id']];validate_annotation(answer,item,config,config['boundary_guideline_version'])
        match=answer['label']==item['reference_label'] and answer['rule_id']==item['reference_rule']
        if not match:raise ValueError('Не пройден пограничный контроль')
        boundary.append({**item,'actual_label':answer['label'],'confidence':answer['confidence'],
                         'rationale':answer['rationale'],'matches_rule_reference':match})
    write_csv(root/'results/boundary_control.csv',boundary)
    stats={'prepared_on':config['prepared_on'],'dataset_version':version,'guideline_version':guideline,'label_version':labels,'preprocessing_version':prep,
           'raw_records':len(raw),'clean_records':len(clean),'excluded_records':len(removed),'pilot_records':len(items),
           'annotation_answers':sum(len(x) for x in passes),'human_annotators':2,'independent_human_annotators':2,
           'independence_basis':'student_confirmation_and_two_submitted_forms',
           'human_agreement_criterion_met':not agreement['disagreements'] and all(r['human_verified'] for r in final),
           'inter_annotator_agreement':agreement['agreement'],'expected_agreement':agreement['expected_agreement'],'cohen_kappa':agreement['cohen_kappa'],
           'agreement':agreement,'pilot_classes':dict(Counter(r['final_label'] for r in final)),
           'confidence_by_annotator':{p['annotator_id']:dict(Counter(r['confidence'] for r in rows)) for p,rows in zip(participants,passes)},
           'pilot_corrected_labels':sum(r['final_label']!='спорный' and (r['final_label']!=r['label_a'] or r['final_label']!=r['label_b']) for r in final),
           'corrections_relative_to_first_pass':sum(r['final_label']!='спорный' and r['final_label']!=r['label_a'] for r in final),
           'corrections_relative_to_second_pass':sum(r['final_label']!='спорный' and r['final_label']!=r['label_b'] for r in final),
           'pending_pilot_cases':sum(r['final_label']=='спорный' for r in final),
           'disagreements':len(agreement['disagreements']),'quarantined_records':len(quarantine),
           'human_verified_records':sum(r['human_verified'] for r in clean),'boundary_cases':len(boundary),
           'boundary_reference_matches':sum(r['matches_rule_reference'] for r in boundary),
           'ambiguous_boundary_cases':sum(r['actual_label']=='спорный' for r in boundary),
           'boundary_control_type':'AI_rule_demonstration_not_human_agreement',
           'input_fields':['title','description'],'vectorizer_train_documents':len(train),'vocabulary_size':len(vectorizer['vocabulary']),
           'model_trained':False,'independent_evaluation_ready':False,'split_statistics':split_stats,'overlaps':overlaps}
    write_json(root/'results/annotation_statistics.json',stats)
    write_json(root/'results/agreement.json',{'comparison':'two_submitted_human_passes','annotator_a':participants[0]['annotator_id'],
        'annotator_b':participants[1]['annotator_id'],'independence_basis':stats['independence_basis'],**agreement})
    write_csv(root/'results/split_statistics.csv',split_stats);write_csv(root/'results/split_overlaps.csv',overlaps)
    write_json(root/'VERSION.json',{'dataset':version,'parent_dataset':parent,'source_dataset':'1.1','guideline':guideline,
        'labels':labels,'preprocessing':prep,'created_on':config['prepared_on'],
        'clean_sha256':hashlib.sha256((root/'data/clean.jsonl').read_bytes()).hexdigest(),
        'prepare_code_sha256':hashlib.sha256((root/'prepare.py').read_bytes()).hexdigest(),
        'input_manifest_sha256':hashlib.sha256((root/'input_hashes.json').read_bytes()).hexdigest()})
    render_reports(root,config,stats,final,participants)
    print(json.dumps({'dataset':version,'pilot':len(items),'human_annotators':2,'agreement':agreement['agreement'],
                      'cohen_kappa':agreement['cohen_kappa'],'clean':len(clean)},ensure_ascii=False,indent=2))
    return stats


def render_reports(root, config, stats, final, participants):
    version=config['dataset_version'];parent=config['parent_dataset_version'];guide=config['guideline_version'];prep=config['preprocessing_version']
    n=stats['pilot_records'];matches=stats['agreement']['matches'];kept=stats['clean_records']
    human_checked=stats['human_verified_records'];not_checked=kept-human_checked
    topics=sum(r['groups'] for r in stats['split_statistics'])
    resolved=sum(r['final_label']!='спорный' for r in final)
    participant_names=' и '.join(p['annotator_id'] for p in participants)
    def number(value):return f'{value:.4f}'.replace('.',',')
    kappa=stats['cohen_kappa'];kappa_text=number(kappa) if kappa is not None else 'не определена'
    observed=number(stats['inter_annotator_agreement']);expected=number(stats['expected_agreement'])
    formula=(f'Расчёт: ({observed} - {expected}) / (1 - {expected}) = {kappa_text}.' if kappa is not None
             else 'Каппа не определена: ожидаемое согласие равно 1, знаменатель равен нулю.')
    counts_a=stats['agreement']['left_counts'];counts_b=stats['agreement']['right_counts']
    balanced=(set(counts_a)==set(CLASSES) and counts_a==counts_b and len(set(counts_a.values()))==1)
    frequency_text=(f'У обоих участников по {next(iter(counts_a.values()))} метки каждого класса.' if balanced
                    else 'Частоты классов каждого участника записал в results/agreement.json.')
    summary=[{'Разметчик':p['annotator_id'],'Карточек':n,'Высокая уверенность':stats['confidence_by_annotator'][p['annotator_id']].get('высокая',0),'Средняя':stats['confidence_by_annotator'][p['annotator_id']].get('средняя',0)} for p in participants]
    results=f'''# Результаты разметки

Разметку пилота выполнили {participant_names}. Каждый заполнил отдельный бланк на {n} одинаковых карточек по инструкции {guide}. Самостоятельность заполнения подтверждена участником проекта. Первичные ответы сохранил в исходных Word-файлах и отдельно извлёк в CSV, не исправляя категории, уверенность, цитаты и объяснения участников.

Для пилота использовал только train: по три карточки каждого исходного класса, из двух тем каждой категории. Примеры инструкции исключил. Три карточки с ответами, уже показанными в чате, заменил до передачи бланков. Старый ИИ-пилот сохранил в annotations/ai_history и в согласие людей не включал.

{table(summary)}

## Согласие и итоговые метки
Совпали {matches} из {n} категорий. Доля совпадений: {observed}; ожидаемое случайное согласие: {expected}. Каппа Коэна: {kappa_text}. {formula} {frequency_text}

Расхождений: {stats['disagreements']}. Карточек с исправлением исходной метки после разбора: {stats['pilot_corrected_labels']}; нерешённых случаев: {stats['pending_pilot_cases']}; карантин: {stats['quarantined_records']} карточек. В pilot_final.csv записал {len(final)} итоговых записей, из них {resolved} с уверенной категорией; основания - в decision_log.csv. При совпадении принимается общая уверенная категория. При расхождении или спорном ответе сохраняются обе метки, а тема откладывается до отдельного человеческого разбора.

В исходном бланке Жукова указано 06.12.2026. Уточнил фактическую дату заполнения: 13.12.2026. Исходник сохранил без изменения, уточнение записал в human_provenance.json. В учёте оба прохода датированы 13.12.2026.

## Вывод и ограничения
На этом пилоте совпали {matches} из {n} решений двух участников. Результат относится к рассмотренным примерам: выборка мала, баланс задан искусственно, тексты синтетические. В текущем clean осталось {not_checked} карточек без двойной человеческой проверки; число нерешённых случаев в пилоте - {stats['pending_pilot_cases']}. Категории test не менял.

Согласие людей относится к выбору меток в присланных бланках. Тексты карточек и первоначальная инструкция были подготовлены с помощью ИИ; извлечение ответов, расчёт статистики и оформление автоматизированы. Шесть прежних пограничных ситуаций, включая спорный B06, остались отдельным учебным контролем правил и не входят в показатель человеческого согласия.
'''
    (root/'annotation_results.md').write_text(results,encoding='utf-8')
    card=f'''# Паспорт данных

Набор: {version}, предыдущий: {parent}, исходный: 1.1. Инструкция: {guide}. Метки: {config['label_version']}. Подготовка: {prep}. Дата: {config['prepared_on']}.

## Назначение и происхождение
Подготовил данные для ML-классификации карточек видеопроизводства. Вход - title и description; целевая категория - Подготовка, Монтаж, Моушн-графика или Экспорт. Тексты созданы с помощью ИИ 26 ноября 2026 года, источник S01; дефекты S02 добавлены искусственно. Реальных клиентских данных нет.

## Объём и разметка
Raw: {stats['raw_records']}, clean: {kept}. На исходной очистке исключил три дубля, две записи с неизвестными правами и одну без описания. Карантин после проверки меток: {stats['quarantined_records']} карточек. В clean осталось {topics} тем по три формулировки. Тексты и тематическое разделение сохранил.

Пилот: {n} train-карточек, {stats['annotation_answers']} ответа двух людей. Участники: {participant_names}. Заполнение ими подтверждено участником проекта. Первичные Word-файлы сохранены; CSV извлекаются воспроизводимо. Совпадения: {matches}/{n}, доля {observed}, каппа {kappa_text}; расхождений {stats['disagreements']}. Для {human_checked} карточек указал human_verified=true и human_double_annotated; {not_checked} карточек в clean остались без двойной человеческой проверки. category_gold - унаследованное имя поля, весь набор экспертным эталоном не стал.

Состав пилота зафиксировал заранее. Три разобранные в чате карточки и примеры инструкции исключил. Старый ИИ-пилот архивировал отдельно. Уточнение даты Жукова сохранил в журнале происхождения, оригинал не менял.

## Разделение и подготовка
{table([{'Выборка':x['split'],'Карточек':x['cards'],'Тем':x['groups'],'Двойная разметка':x['pilot_checked']} for x in stats['split_statistics']])}

Общих ID, тем и точных хешей между частями нет. Источник и группа происхождения общие, независимости по авторам нет. Test ранее просматривался в EDA; его тексты и категории здесь не менял. В X оставил только название и описание. NFC, casefold и токенизация не обучаются. Словарь и IDF вычислил по {stats['vectorizer_train_documents']} train-документам; словарь: {stats['vocabulary_size']} слов. Validation и test преобразовал теми же весами. Классификатор в ЛР 6 не обучал.

Спорная метка сохраняется в журнале; связанная тема не используется для обучения до разбора. Изменение категории требует проверки всех вариантов темы, изменение определения - новой версии инструкции. В карантине: {stats['quarantined_records']} карточек. Шесть пограничных примеров отделены от raw и clean и не являются человеческой двойной разметкой.

## Допуск и ограничения
Допуск: demo_allowed, no_open_license, educational_bundle_only. Открытая лицензия не объявлена. Набор синтетический и русскоязычный, баланс искусственный, пилот и тест малы. Согласие в пилоте не гарантирует правильность на реальных архивах. Версии и хеши: VERSION.json, input_hashes.json.
'''
    (root/'data_card.md').write_text(card,encoding='utf-8')


if __name__=='__main__':
    prepare()
