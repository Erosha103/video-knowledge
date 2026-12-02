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


def validate_annotation(row, item, config):
    for key in ['label','confidence','rule_id','evidence','rationale','annotator_id','annotator_type','guideline_version','annotation_date']:
        if not isinstance(row.get(key),str) or not row[key].strip(): raise ValueError('Не заполнено '+key)
    if row['label'] not in CLASSES+['спорный']: raise ValueError('Недопустимая метка')
    if row['confidence'] not in ['высокая','средняя','низкая']: raise ValueError('Неверная уверенность')
    if config['rule_to_label'].get(row['rule_id'])!=row['label']: raise ValueError('Метка не соответствует правилу')
    if row['evidence'] not in item['title']+'\n'+item['description']: raise ValueError('Цитата отсутствует в тексте')
    if row['guideline_version']!=config['guideline_version']: raise ValueError('Другая версия инструкции')
    if row['label']=='спорный' and row['confidence']!='низкая': raise ValueError('Для спорного нужна низкая уверенность')
    if row['confidence']=='низкая' and row['label']!='спорный': raise ValueError('Недостаточно оснований: нужна спорная метка')
    # Этот контроль проверил полноту обоснования, а не его смысловую истинность.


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


def prepare(root=ROOT):
    root=Path(root)
    for folder in ['data','results','features']:(root/folder).mkdir(exist_ok=True)
    expected=json.loads((root/'input_hashes.json').read_text(encoding='utf-8'))
    for name,digest in expected.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest: raise ValueError('Изменён вход: '+name)
    config=json.loads((root/'input/config.json').read_text(encoding='utf-8'))
    version=config['dataset_version']; parent_version=config['parent_dataset_version']
    source_version=config.get('source_dataset_version',parent_version)
    guideline_version=config['guideline_version']; label_version=config['label_version']
    preprocessing_version=config['preprocessing_version']; prepared_on=config['prepared_on']
    for value in [version,parent_version,source_version,guideline_version,label_version,preprocessing_version]:
        if not isinstance(value,str) or not re.fullmatch(r'\d+\.\d+(?:\.\d+)?',value):
            raise ValueError('Неверный формат версии')
    raw=read_jsonl(root/'input/raw_v1_1.jsonl');clean,removed=clean_raw(raw)
    baseline=read_csv(root/'input/split_v1_1.csv')
    base={r['card_id']:r for r in baseline}
    for r in clean:
        if r['card_id'] not in base or any(str(r[k])!=str(base[r['card_id']][k]) for k in ['source_group','category_gold','split','content_sha256']):
            raise ValueError('Изменён исходный split или текст')
    if len(clean)!=len(baseline): raise ValueError('Не совпал состав clean')
    overlaps=check_splits(clean)
    items={r['item_id']:r for r in read_jsonl(root/'input/pilot_items.jsonl')}
    mapping={r['item_id']:r['card_id'] for r in read_csv(root/'input/pilot_mapping.csv')}
    initial=read_csv(root/'annotations/pilot_initial.csv')
    if set(items)!=set(mapping) or set(items)!={r['item_id'] for r in initial} or len(initial)!=len(items):
        raise ValueError('Разметка не соответствует пилоту')
    byid={r['card_id']:r for r in clean};final=[];journal=[]
    planned=config['pilot_card_ids']
    if len(planned)!=len(set(planned)) or set(mapping.values())!=set(planned) or len(mapping)!=len(planned):
        raise ValueError('Пилот не соответствует заранее выбранным карточкам')
    selected=[byid[cid] for cid in planned if cid in byid]
    if len(selected)!=len(planned) or any(r['split']!='train' for r in selected):
        raise ValueError('Пилот вышел за train')
    for category in CLASSES:
        subset=[r for r in selected if r['category_gold']==category]
        if len(subset)!=config['pilot_per_class'] or len({r['source_group'] for r in subset})!=config['pilot_groups_per_class']:
            raise ValueError('Нарушен план охвата пилота')
    examples=set(re.findall(r'VK\d{3}',(root/'annotation_guideline.md').read_text(encoding='utf-8')))
    if examples & set(planned) or not examples <= {r['card_id'] for r in clean if r['split']=='train'}:
        raise ValueError('Примеры инструкции пересекаются с пилотом или вышли за train')
    for a in initial:
        item=items[a['item_id']];cid=mapping[a['item_id']]
        if byid[cid]['split']!='train': raise ValueError('Пилот вышел за train')
        if any(item[f]!=byid[cid][f] for f in ['title','description']): raise ValueError('Изменён текст пилота')
        validate_annotation(a,item,config)
        final.append({**a,'card_id':cid,'initial_label':a['label'],'final_label':a['label'],
                      'final_status':'provisional_ai_controlled','human_verified':False})
        journal.append({'item_id':a['item_id'],'card_id':cid,'initial_label':a['label'],'final_label':a['label'],
                        'decision':'сохранить предварительную метку','reason':a['rationale'],
                        'guideline_version':guideline_version,'label_version':label_version,'reviewer':'ai_assistant_01','reviewer_type':'AI_assistant','date':prepared_on})
    if any(a['label']=='спорный' for a in initial):
        raise ValueError('Спорные метки пилота требуют решения до выпуска набора')
    controlled={r['card_id']:r for r in final if r['final_label']!='спорный'}
    # Контрольные ситуации отделены от raw/clean и не меняют test.
    boundaries={r['item_id']:r for r in json.loads((root/'input/boundary_cases.json').read_text(encoding='utf-8'))}
    boundary_reviews=read_csv(root/'annotations/boundary_review.csv');boundary_result=[]
    if len(boundary_reviews)!=len(boundaries) or set(boundaries)!={r['item_id'] for r in boundary_reviews}: raise ValueError('Неполный или повторный контроль границ')
    for a in boundary_reviews:
        case=boundaries[a['item_id']];validate_annotation(a,case,config)
        match=a['label']==case['reference_label'] and a['rule_id']==case['reference_rule']
        if not match: raise ValueError('Не пройден пограничный контроль: '+a['item_id'])
        boundary_result.append({**case,'actual_label':a['label'],'confidence':a['confidence'],'rationale':a['rationale'],'matches_rule_reference':match})
        if a['label']=='спорный':
            journal.append({'item_id':a['item_id'],'card_id':'','initial_label':a['label'],'final_label':'спорный',
                            'decision':'вернуть для разделения; не добавлять в основной набор','reason':a['rationale'],
                            'guideline_version':guideline_version,'label_version':label_version,'reviewer':'ai_assistant_01','reviewer_type':'AI_assistant','date':prepared_on})
    write_csv(root/'annotations/pilot_final.csv',final)
    write_csv(root/'annotations/decision_log.csv',journal)
    write_csv(root/'results/boundary_control.csv',boundary_result)
    compatibility=sum(byid[r['card_id']]['category_gold']==r['final_label'] for r in final)
    for r in clean:
        cid=r['card_id'];review=controlled.get(cid)
        r['dataset_version']=version;r['parent_dataset_version']=parent_version;r['source_dataset_version']=source_version
        r['guideline_version']=guideline_version;r['label_version']=label_version;r['preprocessing_version']=preprocessing_version
        r['reviewed_in_pilot']=bool(review);r['human_verified']=False
        r['review_status']='ai_pilot_checked' if review else 'not_reviewed'
        r['label_origin']='draft_constructed'
        if review:
            r['category_gold']=review['final_label'];r['annotation_status']='ai_reviewed_provisional'
    check_splits(clean)
    write_jsonl(root/'data/clean.jsonl',clean)
    raw_version=[dict(r,dataset_version=version,parent_dataset_version=parent_version,source_dataset_version=source_version) for r in raw]
    write_jsonl(root/'data/raw.jsonl',raw_version)
    write_csv(root/'data/exclusions.csv',removed)
    write_csv(root/'data/split_manifest.csv',[{k:r[k] for k in ['card_id','source_group','category_gold','split','content_sha256','review_status']} for r in clean])
    train=[r for r in clean if r['split']=='train'];vectorizer=fit_vectorizer(train,preprocessing_version)
    write_json(root/'data/vectorizer.json',vectorizer)
    feature_stats=[]
    for split in ['train','validation','test']:
        subset=[r for r in clean if r['split']==split];vectors=transform(subset,vectorizer)
        write_jsonl(root/f'features/{split}.jsonl',vectors)
        write_csv(root/f'data/labels_{split}.csv',[{k:r[k] for k in ['card_id','category_gold','source_group','review_status','human_verified']} for r in subset])
        feature_stats.append({'split':split,'cards':len(subset),'groups':len({r['source_group'] for r in subset}),
                              'pilot_checked':sum(r['reviewed_in_pilot'] for r in subset),'empty_feature_vectors':sum(not r['indices'] for r in vectors)})
    stats={'prepared_on':prepared_on,'dataset_version':version,'guideline_version':guideline_version,'label_version':label_version,'preprocessing_version':preprocessing_version,
           'raw_records':len(raw),'clean_records':len(clean),'excluded_records':len(removed),
           'pilot_records':len(initial),'pilot_classes':dict(Counter(r['final_label'] for r in final)),
           'pilot_confidence':dict(Counter(r['confidence'] for r in final)),
           'pilot_corrected_labels':sum(r['initial_label']!=r['final_label'] for r in final),
           'matches_inherited_draft_labels':compatibility,'boundary_cases':len(boundary_result),
           'boundary_reference_matches':sum(r['matches_rule_reference'] for r in boundary_result),
           'ambiguous_boundary_cases':sum(r['actual_label']=='спорный' for r in boundary_result),
           'independent_human_annotators':0,'annotator_type':'AI_assistant','inter_annotator_agreement':None,'cohen_kappa':None,
           'control_method':config['agreement_method'],'input_fields':['title','description'],
           'vectorizer_train_documents':len(train),'vocabulary_size':len(vectorizer['vocabulary']),
           'model_trained':False,'independent_evaluation_ready':False,'split_statistics':feature_stats,'overlaps':overlaps}
    write_json(root/'results/annotation_statistics.json',stats)
    write_csv(root/'results/split_statistics.csv',feature_stats)
    write_csv(root/'results/split_overlaps.csv',overlaps)
    write_json(root/'VERSION.json',{'dataset':version,'parent_dataset':parent_version,'source_dataset':source_version,'guideline':guideline_version,'labels':label_version,'preprocessing':preprocessing_version,
                                   'created_on':prepared_on,'clean_sha256':hashlib.sha256((root/'data/clean.jsonl').read_bytes()).hexdigest(),
                                   'prepare_code_sha256':hashlib.sha256((root/'prepare.py').read_bytes()).hexdigest(),
                                   'input_manifest_sha256':hashlib.sha256((root/'input_hashes.json').read_bytes()).hexdigest()})
    results=f'''# Результаты пилотной разметки

Для пилота выбрал {len(initial)} карточек train, по три каждого чернового класса. Обе train-темы каждой категории попали в пилот. В файле для разметки оставил только item_id, название и описание; прежнюю категорию и служебные признаки убрал. Однако работу выполнил тот же ИИ-ассистент, которому был известен контекст проекта. Слепую независимую проверку человеком я не заявлял.

{table([{'категория':c,'карточек':stats['pilot_classes'].get(c,0)} for c in CLASSES])}

Уверенность: {stats['pilot_confidence']}. Это оценки разметчика, не вероятности. Первичные метки сохранил в annotations/pilot_initial.csv, финальные - в annotations/pilot_final.csv. Изменённых категорий: {stats['pilot_corrected_labels']}. С прежними конструктивными метками совпали {compatibility} из {len(final)} решений; это сверка со старым черновиком, не межэкспертное согласие.

## Альтернативный контроль
Второго разметчика не было. Вместо коэффициента согласия проверил для каждой метки применённое правило, дословную цитату и причину решения, затем разобрал шесть пограничных контрольных примеров. Поля и соответствие выбранного правила метке проверил кодом; смысл обоснований был проверен тем же ИИ-ассистентом. Эти проверки не независимы и не доказывают правильность инструкции для нового человека. Каппа не рассчитывалась.

{table([{'ID':r['item_id'],'ожидание по правилу':r['reference_label'],'ответ':r['actual_label'],'совпало':r['matches_rule_reference']} for r in boundary_result])}

Получил {stats['boundary_reference_matches']} из {len(boundary_result)} совпадений с учебными правилами. В B06 сохранил «спорный»: два равноправных действия относились к разным классам. В журнале указал необходимость разделения, в основной набор случай не добавлял. Контрольные примеры были созданы отдельно, а их эталоны и ответы подготовлены тем же ИИ-ассистентом; это проверка применения заданных правил, не оценка согласия людей. Журнал оснований - annotations/decision_log.csv.

В пилотной разметке расхождений с исходными категориями не было. Для будущей человеческой проверки оставил пустой annotations/human_review_template.csv. Пока 12 меток после пилота остались предварительными, остальные 36 не пересматривал. В test метки и тексты не менял.
'''
    (root/'annotation_results.md').write_text(results,encoding='utf-8')
    card=f'''# Паспорт данных

Набор: {version}, предыдущий: {parent_version}, исходный: {source_version}. Инструкция: {guideline_version}. Метки: {label_version}. Подготовка: {preprocessing_version}. Дата: {prepared_on}.

## Назначение и происхождение
Подготовил данные для классификации карточек видеопроизводства по названию и описанию. Сохранил четыре категории: Подготовка, Монтаж, Моушн-графика, Экспорт. Тексты были созданы с помощью ИИ 26 ноября, источник S01; контрольные дефекты S02 были добавлены искусственно. Исходный снимок из ЛР 5 сохранил в input/raw_v1_1.jsonl, прежний паспорт - в input/data_card_lab5.md. Реальных клиентских архивов и персональных сведений в наборе нет.

## Состав и разметка
Raw: {len(raw)}, clean: {len(clean)}. Исключил три дубля, две записи unknown и одну без описания, по прежним правилам. Осталось 16 тем по три формулировки, по 12 карточек каждого класса. Тексты, категории и тематическое разделение не изменил. В этой версии сохранил статусы разметки и исправил согласованность версий в файлах подготовки.

Пилот: {len(final)} train-карточек, разметчик - ИИ-ассистент. Первичные и итоговые ответы сохранил раздельно, изменённых категорий: {stats['pilot_corrected_labels']}. Для них указал ai_reviewed_provisional, для остальных 36 сохранил draft_constructed. Название поля category_gold унаследовал, но проверенным экспертным эталоном эти метки не являются. Независимых человеческих разметчиков не было. Альтернативный контроль: правило, цитата, основание и шесть отдельных пограничных случаев; каппа не вычислялась. В B06 сохранил спорный статус и решение разделить поручения. Эти шесть случаев не входят в 54 raw и 48 clean.

## Split и подготовка
Train: 24 карточки / 8 тем, validation: 12 / 4, test: 12 / 4. Общих ID, тем и точных хешей между split нет. Источник и группа происхождения общие, поэтому независимую оценку по авторам этот набор не обеспечивает. Все 12 карточек пилота были взяты только из train. Старый test уже просматривался в EDA; прогнозы по нему не подбирались, метки в этой работе не корректировались.

В X оставил только title и description. NFC, casefold и правила токенизации задал заранее; словарь и IDF рассчитал на {len(train)} train-документах. Размер словаря: {len(vectorizer['vocabulary'])}. Validation и test преобразовал неизменными весами. ID, теги, группы, split и category_gold в текст не добавлял. Классификатор не обучал.

## Допуск и ограничения
Сохранил demo_allowed, no_open_license и educational_bundle_only: тексты разрешены для учебного комплекта, открытая лицензия не объявлена. Unknown исключены. Все данные синтетические, русскоязычные, одного периода и способа создания; баланс искусственный, тест мал, разметка предварительная. Проверка правил тем же ИИ не заменила независимого человека. Нельзя заявлять качество на рабочих архивах или измеренную экономию времени.

Следующий шаг - пилот с новым человеком по трём пограничным ситуациям и пересмотр затронутых меток при изменении инструкции. Затем потребуется сбор реальных разрешённых источников и новый независимый тест. Для ЛР 7 подготовил data/clean.jsonl, data/split_manifest.csv, data/vectorizer.json и features/ вместе со статусами меток. Ответственный за учебный набор - автор работы.
'''
    (root/'data_card.md').write_text(card,encoding='utf-8')
    print(json.dumps({'dataset_version':version,'clean':len(clean),'pilot':len(final),'boundary_cases':len(boundary_result),
                      'train_documents_for_idf':len(train),'vocabulary_size':len(vectorizer['vocabulary']),
                      'independent_human_annotators':0},ensure_ascii=False,indent=2))
    return stats


if __name__=='__main__':
    prepare()
