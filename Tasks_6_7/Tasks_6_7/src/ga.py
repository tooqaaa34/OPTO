import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,joblib,matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
F=[f'Feature{i}' for i in range(1,129)]
def run(source,out,emerging=False):
    rng=np.random.default_rng(42); prefix='emerging_' if emerging else ''
    train=pd.read_csv(source/'train_data.csv'); val=pd.read_csv(source/'validation_data.csv')
    if emerging:
        train=train[train['class']!=4]; val=val[val['class']!=4]
    scaler=StandardScaler().fit(train[F]); X=scaler.transform(train[F]); V=scaler.transform(val[F]); y=train['class']; z=val['class']
    cache={}; history=[]
    def model(): return DecisionTreeClassifier(random_state=42,max_depth=10,min_samples_leaf=3)
    def score(m):
        key=''.join(map(str,m.astype(int)))
        if key not in cache:
            f=f1_score(z,model().fit(X[:,m],y).predict(V[:,m]),average='macro',zero_division=0)
            cache[key]=(f-.08*m.mean(),f,int(m.sum()))
        return cache[key]
    baseline=score(np.ones(128,dtype=bool))
    pop=[rng.random(128)<p for p in np.linspace(.05,.4,10)]
    for g in range(7):
        for m in pop:
            if not m.any(): m[rng.integers(128)]=True
        ranked=sorted(pop,key=lambda m:score(m)[0],reverse=True); best=ranked[0].copy(); fitness,f1,k=score(best)
        history.append(dict(generation=g+1,best_fitness=fitness,validation_macro_f1=f1,selected_count=k,mean_fitness=np.mean([score(m)[0] for m in pop])))
        if g==6: break
        def tournament(): return max([pop[i] for i in rng.choice(10,3,replace=False)],key=lambda m:score(m)[0])
        children=[m.copy() for m in ranked[:2]]
        while len(children)<10:
            a,b=tournament(),tournament(); c=np.where(rng.random(128)<.5,a,b) if rng.random()<.9 else a.copy(); c ^= rng.random(128)<1/128; children.append(c)
        pop=children
    selected=[f for f,m in zip(F,best) if m]; r=out/'results'; d=out/'datasets'; mo=out/'models'
    for p in [r,d,mo]: p.mkdir(parents=True,exist_ok=True)
    h=pd.DataFrame(history); h.to_csv(r/f'{prefix}ga_history.csv',index=False)
    pd.DataFrame([dict(chromosome=k,fitness=v[0],validation_macro_f1=v[1],selected_count=v[2]) for k,v in cache.items()]).to_csv(r/f'{prefix}evaluated_chromosomes.csv',index=False)
    pd.DataFrame({'feature':F,'selected':best.astype(int)}).to_csv(r/f'{prefix}best_chromosome.csv',index=False)
    clf=model().fit(X[:,best],y); pd.DataFrame({'feature':selected,'model_importance':clf.feature_importances_}).to_csv(r/f'{prefix}selected_features.csv',index=False)
    joblib.dump(clf,mo/f'{prefix}ga_classifier.joblib'); joblib.dump(scaler,mo/f'{prefix}scaler.joblib')
    # Test and future data are read only after the feature mask is frozen.
    splits={'train':train,'validation':val,'test':pd.read_csv(source/'test_data.csv'),'new_data':pd.read_csv(source/'new_data.csv')}
    if emerging: splits['test']=splits['test'][splits['test']['class']!=4]
    counts={}
    for name,frame in splits.items():
        result=pd.DataFrame(scaler.transform(frame[F]),columns=F,index=frame.index)[selected].copy(); result['class']=frame['class']; result.to_csv(d/f'{prefix}{name}_selected.csv',index=False); counts[name]=len(result)
    summary=dict(selected_features=selected,selected_count=len(selected),validation_macro_f1=f1,fitness=fitness,all_features_validation_macro_f1=baseline[1],all_features_fitness=baseline[0],population=10,generations=7,penalty=.08,mutation_probability=1/128,crossover_probability=.9,tournament_size=3,elite_count=2,seed=42,classifier='DecisionTreeClassifier(max_depth=10,min_samples_leaf=3)',unique_evaluations=len(cache),rows=counts)
    (r/f'{prefix}summary.json').write_text(json.dumps(summary,indent=2)); print(summary,flush=True)
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(h.generation,h.best_fitness,label='Best fitness',marker='o'); ax.plot(h.generation,h.mean_fitness,label='Mean fitness'); ax.plot(h.generation,h.validation_macro_f1,label='Validation macro-F1'); ax.set(xlabel='Generation',ylabel='Score',title=prefix+'GA convergence'); ax.legend(); fig.tight_layout(); fig.savefig(r/f'{prefix}ga_convergence.png',dpi=160); plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]); a=p.parse_args(); run(a.source,a.output); run(a.source,a.output,True)
