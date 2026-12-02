"""Проверки утечки и воспроизводимости на изменённых временных копиях."""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
import copy
import hashlib
import io
import json
import math
import shutil
import prepare as project

ROOT=Path(__file__).resolve().parent


def expect_error(action, message):
    try:
        action()
    except ValueError as exc:
        if message not in str(exc): raise AssertionError(str(exc)) from exc
    else:
        raise AssertionError('Нарушение не обнаружено: '+message)


def run_checks(root=ROOT):
    root=Path(root);clean=project.read_jsonl(root/'data/clean.jsonl')
    original=project.fit_vectorizer([r for r in clean if r['split']=='train'])
    reports=[]
    def record(name): reports.append({'check':name,'result':'passed'})
    # Словарь и IDF не должны измениться от произвольной замены test или validation.
    for split in ['test','validation']:
        changed=copy.deepcopy(clean)
        for r in changed:
            if r['split']==split:
                r['title']='новоесловотольковпроверке';r['description']='новоесловотольковпроверке '*20
                r['category_gold']='подставнаяметка'
        state=project.fit_vectorizer([r for r in changed if r['split']=='train'])
        assert state==original and 'новоесловотольковпроверке' not in state['vocabulary']
        record(split+'_does_not_change_vocabulary_or_idf')
    expect_error(lambda:project.fit_vectorizer(clean),'только на train')
    record('fit_rejects_non_train_records')
    # Служебные поля не должны попадать в X.
    injected=copy.deepcopy(clean)
    for r in injected:
        r['tags']=['метаданныеутечка'];r['category_gold']='метаданныеутечка';r['author_group']='метаданныеутечка'
    assert project.fit_vectorizer([r for r in injected if r['split']=='train'])==original
    assert project.transform(injected,original)==project.transform(clean,original)
    record('metadata_does_not_change_text_features')
    crossed=copy.deepcopy(clean)
    next(r for r in crossed if r['split']=='test')['source_group']=clean[0]['source_group']
    expect_error(lambda:project.check_splits(crossed),'пересекает split')
    record('group_overlap_is_rejected')
    forbidden=copy.deepcopy(clean);forbidden[0]['rights_status']='unknown'
    expect_error(lambda:project.check_splits(forbidden),'нет допуска')
    record('unknown_rights_in_clean_is_rejected')
    # Проверка арифметики на маленьком примере с известным ответом.
    tiny=[{'card_id':'A','title':'alpha','description':'beta beta','split':'train'},
          {'card_id':'B','title':'beta','description':'','split':'train'}]
    state=project.fit_vectorizer(tiny)
    assert state['vocabulary']==['alpha','beta']
    alpha=math.log(3/2)+1
    assert math.isclose(state['idf'][0],alpha) and state['idf'][1]==1
    values=project.transform(tiny,state)[0]['values'];den=math.sqrt(alpha**2+4)
    assert all(math.isclose(a,b,rel_tol=1e-12) for a,b in zip(values,[alpha/den,2/den]))
    record('tfidf_matches_known_two_document_example')
    config=json.loads((root/'input/config.json').read_text(encoding='utf-8'))
    annotation=project.read_csv(root/'annotations/pilot_initial.csv')[0]
    item={r['item_id']:r for r in project.read_jsonl(root/'input/pilot_items.jsonl')}[annotation['item_id']]
    broken=dict(annotation,confidence='')
    expect_error(lambda:project.validate_annotation(broken,item,config),'Не заполнено confidence')
    expect_error(lambda:project.validate_annotation(dict(annotation,evidence='несуществующая цитата'),item,config),'Цитата отсутствует')
    expect_error(lambda:project.validate_annotation(dict(annotation,confidence='низкая'),item,config),'Недостаточно оснований')
    record('missing_confidence_and_fabricated_evidence_are_rejected')
    with TemporaryDirectory(prefix='lab6-boundary-') as name:
        tmp=Path(name)/'bundle';shutil.copytree(root,tmp)
        rows=project.read_csv(tmp/'annotations/boundary_review.csv')
        next(r for r in rows if r['item_id']=='B02').update(label='Экспорт',rule_id='R4')
        project.write_csv(tmp/'annotations/boundary_review.csv',rows)
        hashes=json.loads((tmp/'input_hashes.json').read_text(encoding='utf-8'))
        hashes['annotations/boundary_review.csv']=hashlib.sha256((tmp/'annotations/boundary_review.csv').read_bytes()).hexdigest()
        project.write_json(tmp/'input_hashes.json',hashes)
        expect_error(lambda:project.prepare(tmp),'Не пройден пограничный контроль')
    record('failed_boundary_control_stops_dataset_release')
    with TemporaryDirectory(prefix='lab6-check-') as name:
        tmp=Path(name)/'bundle';shutil.copytree(root,tmp)
        # Моделировал спорный ответ в новой временной версии входных меток.
        rows=project.read_csv(tmp/'annotations/pilot_initial.csv')
        rows[0].update(label='спорный',confidence='низкая',rule_id='R0',rationale='Действие требует обсуждения.')
        project.write_csv(tmp/'annotations/pilot_initial.csv',rows)
        hashes=json.loads((tmp/'input_hashes.json').read_text(encoding='utf-8'))
        hashes['annotations/pilot_initial.csv']=hashlib.sha256((tmp/'annotations/pilot_initial.csv').read_bytes()).hexdigest()
        project.write_json(tmp/'input_hashes.json',hashes)
        expect_error(lambda:project.prepare(tmp),'Спорные метки пилота')
    record('unresolved_pilot_label_stops_dataset_release')
    # Полный повтор подготовки должен дать те же файлы, а входные метки не измениться.
    immutable={name:(root/name).read_bytes() for name in json.loads((root/'input_hashes.json').read_text())}
    with TemporaryDirectory(prefix='lab6-repeat-') as name:
        tmp=Path(name)/'bundle';shutil.copytree(root,tmp)
        with redirect_stdout(io.StringIO()):project.prepare(tmp)
        paths=[f for folder in ['data','features'] for f in (root/folder).iterdir() if f.is_file()]
        paths += [root/'VERSION.json',root/'annotation_results.md',root/'data_card.md',
                  root/'annotations/pilot_final.csv',root/'annotations/decision_log.csv',
                  root/'results/annotation_statistics.json',root/'results/boundary_control.csv',
                  root/'results/split_statistics.csv',root/'results/split_overlaps.csv']
        for f in paths: assert f.read_bytes()==(tmp/f.relative_to(root)).read_bytes(),str(f)
    assert all((root/name).read_bytes()==body for name,body in immutable.items())
    record('full_rebuild_is_identical_and_initial_labels_unchanged')
    project.write_json(root/'results/preprocessing_checks.json',reports)
    print('\n'.join(r['check']+': '+r['result'] for r in reports))
    return reports


if __name__=='__main__':
    run_checks()
