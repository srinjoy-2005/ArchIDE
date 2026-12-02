import json,os
d=os.path.dirname(os.path.abspath(__file__))
def n(i,b,label,pv=None,x=0,cm='',ins=('in',),outs=('out',)):
    return {'id':i,'type':'custom','position':{'x':x,'y':100},'data':{'block_id':b,'label':label,'paramValues':pv or {},'custom_module_id':cm,
      'inputs':[{'id':k,'name':k,'type':'tensor'} for k in ins],'outputs':[{'id':k,'name':k,'type':'tensor'} for k in outs],'params':[]}}
def e(i,s,t): return {'id':i,'source':s,'sourceHandle':'out','target':t,'targetHandle':'in'}
bad={'name':'badblock','nodes':[n('a','input','In A',{'shape':'(4, 3)'},0,ins=()),n('b','input','In B',{'shape':'(3, 4)'},0,ins=()),
 n('mul','mul','Multiply (BAD)',{},300),n('o','output','Output',{},600,outs=())],
 'edges':[e('e1','a','mul'),e('e2','b','mul'),e('e3','mul','o')]}
main={'name':'main','nodes':[n('in','input','Input',{'shape':'(4, 3)'},0,ins=()),n('sub','custom_module','BadBlock',{},300,cm='modules/badblock'),
 n('out','output','Output',{},600,outs=())],'edges':[e('m1','in','sub'),e('m2','sub','out')]}
json.dump(main,open(d+'/graphs/main.arch','w'),indent=2);json.dump(bad,open(d+'/graphs/modules/badblock.arch','w'),indent=2)
