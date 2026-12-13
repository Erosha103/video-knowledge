"""Проверки реального пайплайна и искусственных конфликтов во временных копиях."""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from zipfile import ZipFile,ZIP_DEFLATED
from xml.etree import ElementTree as ET
import copy,hashlib,io,json,math,shutil
import prepare as project
ROOT=Path(__file__).resolve().parent

def expect_error(action, message):
    try:action()
    except ValueError as exc:
        assert message in str(exc),str(exc)
    else:raise AssertionError('Нарушение не обнаружено: '+message)

def refresh_hashes(root):
    hashes=json.loads((root/'input_hashes.json').read_text())
    for name in hashes:hashes[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
    project.write_json(root/'input_hashes.json',hashes)

def change_form(root,label,confidence,rule_unused=None):
    """Искусственная метка второго участника только для теста, не реальный ответ."""
    provenance=json.loads((root/'input/human_provenance.json').read_text())
    participant=provenance['participants'][1];path=root/participant['source_document']
    with ZipFile(path) as z:files={name:z.read(name) for name in z.namelist()}
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    xml=ET.fromstring(files['word/document.xml']);table=xml.findall('.//w:tbl',ns)[1]
    for row_index,value in [(0,label),(1,confidence),(3,'Искусственный конфликт только для проверки программы.')]:
        cell=table.findall('w:tr',ns)[row_index].findall('w:tc',ns)[1]
        texts=cell.findall('.//w:t',ns);texts[0].text=value
        for t in texts[1:]:t.text=''
    files['word/document.xml']=ET.tostring(xml,encoding='utf-8',xml_declaration=True)
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)
    participant['source_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    project.write_json(root/'input/human_provenance.json',provenance);refresh_hashes(root)

def run_checks(root=ROOT):
    root=Path(root);reports=[]
    def record(name):reports.append({'check':name,'result':'passed'})
    clean=project.read_jsonl(root/'data/clean.jsonl');train=[r for r in clean if r['split']=='train']
    original=project.fit_vectorizer(train)
    for split in ['test','validation']:
        changed=copy.deepcopy(clean)
        for row in changed:
            if row['split']==split:row.update(title='новоесловотольковпроверке',description='новоесловотольковпроверке '*20,category_gold='подставнаяметка')
        assert project.fit_vectorizer([r for r in changed if r['split']=='train'])==original
        record(split+'_does_not_change_vocabulary_or_idf')
    expect_error(lambda:project.fit_vectorizer(clean),'только на train');record('fit_rejects_non_train_records')
    changed=copy.deepcopy(clean)
    for row in changed:row.update(tags=['метаданныеутечка'],category_gold='метаданныеутечка',author_group='метаданныеутечка')
    assert project.fit_vectorizer([r for r in changed if r['split']=='train'])==original
    assert project.transform(changed,original)==project.transform(clean,original)
    record('metadata_does_not_change_text_features')
    changed=copy.deepcopy(clean);next(r for r in changed if r['split']=='test')['source_group']=clean[0]['source_group']
    expect_error(lambda:project.check_splits(changed),'пересекает split');record('group_overlap_is_rejected')
    changed=copy.deepcopy(clean);changed[0]['rights_status']='unknown'
    expect_error(lambda:project.check_splits(changed),'нет допуска');record('unknown_rights_in_clean_is_rejected')
    tiny=[{'card_id':'A','title':'alpha','description':'beta beta','split':'train'}, {'card_id':'B','title':'beta','description':'','split':'train'}]
    state=project.fit_vectorizer(tiny);alpha=math.log(3/2)+1
    assert state['vocabulary']==['alpha','beta'] and math.isclose(state['idf'][0],alpha) and state['idf'][1]==1
    den=math.sqrt(alpha**2+4)
    assert all(math.isclose(a,b,rel_tol=1e-12) for a,b in zip(project.transform(tiny,state)[0]['values'],[alpha/den,2/den]))
    record('tfidf_matches_known_two_document_example')
    config=json.loads((root/'input/config.json').read_text());initial=project.read_csv(root/'annotations/Eroshenkov_Artem_LR6_initial.csv')
    items={r['item_id']:r for r in project.read_jsonl(root/'input/human_pilot_items.jsonl')};annotation=initial[0];item=items[annotation['item_id']]
    expect_error(lambda:project.validate_annotation(dict(annotation,confidence=''),item,config),'Не заполнено confidence')
    expect_error(lambda:project.validate_annotation(dict(annotation,evidence='выдуманная цитата'),item,config),'Цитата отсутствует')
    record('missing_fields_and_fabricated_evidence_are_rejected')
    left=[{'item_id':str(i),'label':project.CLASSES[i%2]} for i in range(12)];right=copy.deepcopy(left)
    for i in [0,1]:right[i]['label']=project.CLASSES[1-i]
    score=project.agreement_report(left,list(reversed(right)))
    assert score['matches']==10 and math.isclose(score['agreement'],10/12) and math.isclose(score['cohen_kappa'],2/3)
    record('agreement_matches_known_example_and_aligns_ids')
    single=[{'item_id':str(i),'label':project.CLASSES[0]} for i in range(3)]
    assert project.agreement_report(single,single)['cohen_kappa'] is None
    expect_error(lambda:project.agreement_report(left,right[:-1]),'одинаковые непустые уникальные ID')
    expect_error(lambda:project.agreement_report(left,right+[right[0]]),'одинаковые непустые уникальные ID')
    record('undefined_kappa_and_duplicate_answers_are_handled')
    provenance=json.loads((root/'input/human_provenance.json').read_text())
    for person in provenance['participants']:
        extracted=project.extract_human_form(root/person['source_document'],person,items,config['guideline_version'])
        assert len(extracted)==12 and all(r['annotator_type']=='human' for r in extracted)
    assert provenance['participants'][1]['source_date']=='2026-12-06'
    assert provenance['participants'][1]['annotation_date']=='2026-12-13'
    assert provenance['date_correction_confirmed_by_user'] is True
    record('source_forms_are_preserved_and_date_correction_is_documented')
    selected=set(config['human_pilot_card_ids']);old=project.read_csv(root/'input/pilot_mapping.csv')
    excluded={r['card_id'] for r in old if r['item_id'] in provenance['replaced_exposed_items']}
    assert not selected&excluded
    assert selected<={r['card_id'] for r in clean if r['split']=='train'}
    record('human_pilot_excludes_shown_answers_and_uses_only_train')
    final=project.read_csv(root/'annotations/pilot_final.csv');stats=json.loads((root/'results/annotation_statistics.json').read_text())
    assert stats['annotation_answers']==24 and stats['human_annotators']==2 and stats['human_verified_records']==12
    assert stats['inter_annotator_agreement']==stats['cohen_kappa']==1.0 and stats['expected_agreement']==.25
    assert sum(r['human_verified'] for r in clean)==12
    assert not any(r['human_verified'] for r in clean if r['split']!='train')
    assert all(r['decision_method']=='two_human_labels_agree' for r in final)
    record('human_agreement_uses_two_passes_and_does_not_verify_all_data')
    for label,confidence in [('спорный','низкая'),('Монтаж','средняя')]:
        with TemporaryDirectory(prefix='lab6-human-conflict-') as name:
            tmp=Path(name)/'bundle';shutil.copytree(root,tmp);change_form(tmp,label,confidence)
            with redirect_stdout(io.StringIO()):project.prepare(tmp)
            decisions=project.read_csv(tmp/'annotations/pilot_final.csv');journal=project.read_csv(tmp/'annotations/decision_log.csv')
            row=decisions[0]
            assert row['label_a']=='Экспорт' and row['label_b']==label and row['final_label']=='спорный'
            assert journal[0]['label_b']==label and journal[0]['decision_method']=='pending_human_adjudication'
            assert len(project.read_csv(tmp/'annotations/quarantine.csv'))==3
            changed=project.read_jsonl(tmp/'data/clean.jsonl');assert len(changed)==45
            assert [r for r in changed if r['split']!='train']==[r for r in clean if r['split']!='train']
            state=json.loads((tmp/'results/annotation_statistics.json').read_text())
            assert state['pilot_corrected_labels']==0 and state['pending_pilot_cases']==1
            report=(tmp/'annotation_results.md').read_text();card=(tmp/'data_card.md').read_text()
            expected_formula=('Расчёт: (0,9167 - 0,2292) / (1 - 0,2292) = 0,8919.' if label=='спорный' else 'Расчёт: (0,9167 - 0,2500) / (1 - 0,2500) = 0,8889.')
            assert expected_formula in report
            assert 'из них 11 с уверенной категорией' in report
            assert 'Совпали 11 из 12' in report and 'Все 12 согласованных' not in report
            assert 'В карантине: 3 карточек' in card and 'осталось 15 тем' in card
            assert '35 карточек в clean остались без двойной человеческой проверки' in card
        record('ambiguous_human_answer_is_logged_and_quarantined' if label=='спорный' else 'human_disagreement_preserves_both_labels_without_copying_first')
    record('reports_follow_actual_metrics_conflicts_and_quarantine')
    second=project.read_csv(root/'annotations/Zhukov_Maksim_LR6_initial.csv')[0]
    decision=dict(second,label='Монтаж',rule_id='R2',rationale='Искусственное решение только для проверки смены метки.')
    assert project.resolve_pair(annotation,second,decision)['final_label']=='Монтаж'
    expect_error(lambda:project.resolve_pair(annotation,second,dict(decision,annotator_type='AI_assistant')),'человеком')
    record('separate_human_adjudication_can_change_the_final_label')
    with TemporaryDirectory(prefix='lab6-human-resolution-') as name:
        tmp=Path(name)/'bundle';shutil.copytree(root,tmp);change_form(tmp,'Монтаж','средняя')
        decision=dict(annotation,rationale='Искусственный тест: принято решение первого участника после разбора конфликта.')
        project.write_csv(tmp/'annotations/human_adjudication.csv',[decision]);refresh_hashes(tmp)
        with redirect_stdout(io.StringIO()):project.prepare(tmp)
        state=json.loads((tmp/'results/annotation_statistics.json').read_text())
        assert state['pilot_corrected_labels']==1 and state['pending_pilot_cases']==0
        assert state['corrections_relative_to_first_pass']==0 and state['corrections_relative_to_second_pass']==1
        assert state['quarantined_records']==0
    record('correction_of_second_pass_is_counted_after_human_resolution')
    with TemporaryDirectory(prefix='lab6-undefined-report-') as name:
        tmp=Path(name);state=copy.deepcopy(stats)
        state.update(cohen_kappa=None,expected_agreement=1.0)
        state['agreement']['left_counts']={project.CLASSES[0]:12}
        state['agreement']['right_counts']={project.CLASSES[0]:12}
        project.render_reports(tmp,config,state,final,provenance['participants'])
        report=(tmp/'annotation_results.md').read_text();card=(tmp/'data_card.md').read_text()
        assert 'Каппа Коэна: не определена' in report and 'знаменатель равен нулю' in report
        assert 'каппа не определена' in card
    record('undefined_kappa_is_explained_in_generated_reports')
    with TemporaryDirectory(prefix='lab6-source-integrity-') as name:
        tmp=Path(name)/'bundle';shutil.copytree(root,tmp)
        path=tmp/provenance['participants'][0]['source_document'];path.write_bytes(path.read_bytes()+b'test')
        expect_error(lambda:project.prepare(tmp),'Изменён вход')
    record('modified_original_form_is_rejected')
    with TemporaryDirectory(prefix='lab6-date-') as name:
        tmp=Path(name)/'bundle';shutil.copytree(root,tmp)
        changed=copy.deepcopy(provenance);changed['participants'][1]['annotation_date']='2026-12-06'
        project.write_json(tmp/'input/human_provenance.json',changed);refresh_hashes(tmp)
        expect_error(lambda:project.prepare(tmp),'Дата разметки раньше')
    record('date_before_form_creation_is_rejected')
    with TemporaryDirectory(prefix='lab6-plan-') as name:
        tmp=Path(name)/'bundle';shutil.copytree(root,tmp)
        changed=copy.deepcopy(config);changed['human_pilot_card_ids']=changed['human_pilot_card_ids'][:-1]
        project.write_json(tmp/'input/config.json',changed);refresh_hashes(tmp)
        expect_error(lambda:project.prepare(tmp),'Пилот не соответствует')
    record('pilot_must_match_predeclared_selection')
    with TemporaryDirectory(prefix='lab6-boundary-') as name:
        tmp=Path(name)/'bundle';shutil.copytree(root,tmp)
        rows=project.read_csv(tmp/'annotations/boundary_review.csv');rows[1].update(label='Экспорт',rule_id='R4')
        project.write_csv(tmp/'annotations/boundary_review.csv',rows);refresh_hashes(tmp)
        expect_error(lambda:project.prepare(tmp),'Не пройден пограничный контроль')
    record('failed_boundary_control_is_detected')
    with TemporaryDirectory(prefix='lab6-version-') as name:
        tmp=Path(name)/'bundle';shutil.copytree(root,tmp)
        changed=copy.deepcopy(config);changed.update(dataset_version='2.2',label_version='2.1',preprocessing_version='1.2')
        project.write_json(tmp/'input/config.json',changed);refresh_hashes(tmp)
        with redirect_stdout(io.StringIO()):project.prepare(tmp)
        assert all(r['dataset_version']=='2.2' and r['label_version']=='2.1' for r in project.read_jsonl(tmp/'data/clean.jsonl'))
        assert json.loads((tmp/'VERSION.json').read_text())['preprocessing']=='1.2'
    record('versions_propagate_to_generated_artifacts')
    inputs={name:(root/name).read_bytes() for name in json.loads((root/'input_hashes.json').read_text())}
    with TemporaryDirectory(prefix='lab6-rebuild-') as name:
        tmp=Path(name)/'bundle';shutil.copytree(root,tmp)
        with redirect_stdout(io.StringIO()):project.prepare(tmp)
        files=[p for folder in ['data','features'] for p in (root/folder).iterdir() if p.is_file()]
        files += [root/'VERSION.json',root/'annotation_results.md',root/'data_card.md']
        files += [root/'annotations'/x for x in ['pilot_initial.csv','pilot_final.csv','decision_log.csv','quarantine.csv']]
        files += [p for p in (root/'results').iterdir() if p.is_file() and p.name!='preprocessing_checks.json']
        for p in files:assert p.read_bytes()==(tmp/p.relative_to(root)).read_bytes(),str(p)
    assert all((root/name).read_bytes()==data for name,data in inputs.items())
    record('full_rebuild_is_identical_and_original_forms_unchanged')
    project.write_json(root/'results/preprocessing_checks.json',reports)
    print('\n'.join(r['check']+': '+r['result'] for r in reports))
    return reports

if __name__=='__main__':run_checks()
