from pathlib import Path
import csv,json,math
R=Path(__file__).resolve().parent
def load(name):return json.loads((R/name).read_text(encoding='utf-8'))
s=load('paired_backend_summary.json');p=load('paired_backend_parity.json');c=load('benchmark_conditions.json');h=load('human_review_summary.json');a=load('validation_mask_box_ablation.json');targets=load('post_phase2_criteria_results.json')
checks=[]
def check(value):
 checks.append(bool(value))
 if not value:raise AssertionError('Aggregate evidence check failed: '+str(len(checks)))
check(s['parity']==p);check(s['environment']==c['environment']);check(c['split']=='val');check(c['unique_images']==126);check(c['families']==21);check(c['repeats_per_backend']==2);check(c['warmups_per_fresh_process']==10);check(c['test_pixels_read'] is False);check(c['model_selection_performed'] is False);check(c['input_sizes']=={'classifier':224,'detector':640,'segmenter':640})
check(h['cases']==30);check(h['distinct_families']==30);check(h['no_problem_found']+h['confirmed_problems']+h['uncertain']==30);check(h['uncertain']==2);check(h['split']=='train');check(h['test_pixels_read'] is False)
csvrows=list(csv.DictReader((R/'paired_backend_benchmark.csv').open(encoding='utf-8')))
for row,saved in zip(s['comparison'],csvrows):
 check(row['backend']==saved['backend']);check(row['timed_requests']==252);check(row['unique_validation_images']==126)
 for k in ['http_p50_ms','http_p95_ms','http_p99_ms','serial_throughput_img_s','peak_sampled_server_RSS_MiB']:check(float(saved[k])==row[k])
 check(row['http_p50_ms']<=row['http_p95_ms']<=row['http_p99_ms'])
check(p['maximum_classifier_fake_score_abs_error']<=1e-4);check(p['classifier_label_agreement']>=.99);check(p['review_decision_agreement']==1);check(p['native_mask_pixel_agreement']>=.999);check(p['detector_box_agreement']>=.99);check(all(p['checks'].values()));check(p['all_checks_passed'] is True)
for row in a['rows']:
 check(row['tp']+row['fn']==105);check(math.isclose(row['precision'],row['tp']/(row['tp']+row['fp'])));check(math.isclose(row['recall'],row['tp']/105));check(math.isclose(row['f1'],2*row['tp']/(2*row['tp']+row['fp']+row['fn'])))
check(targets['criteria_set_date']=='2026-12-01');check('after' in targets['timing_of_criteria']);check([r['verdict'] for r in targets['rows']]==['FAIL','PASS','FAIL']);check(s['test_pixels_read'] is False)
print('FEEDBACK_PUBLIC_VERIFIED:',len(checks),'aggregate, condition and arithmetic checks passed.')
print('No private images, signatures, timing/prediction caches or models read. No test evaluated.')
