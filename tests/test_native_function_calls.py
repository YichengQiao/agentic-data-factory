import unittest
from agentic_factory.native_function_calls import parse_native_function_calls as parse

def specs():
    return [{'type':'function','function':{'name':'f.test','parameters':{'type':'object','properties':{'name':{'type':'string'},'count':{'type':'integer'},'ok':{'type':'boolean'},'ratio':{'type':'number'},'list':{'type':'array'},'data':{'type':'object'},'optional':{'anyOf':[{'type':'string'},{'type':'null'}]},'shorthand':{'type':'float'}}}}}]
def call(params='',name='f.test'):
    return '<tool_call>\n<function='+name+'>\n'+params+'\n</function>\n</tool_call>'
def param(k,v):
    return '<parameter='+k+'>\n'+v+'\n</parameter>\n'

class NativeCallsTest(unittest.TestCase):
    def test_normal(self): self.assertEqual(parse('hello world',specs())['content'],'hello world')
    def test_types_parallel(self):
        text='I can check it.\n'+call(param('name','001')+param('count','7')+param('ok','true')+param('ratio','-0.25')+param('list','[1,"x",false]')+param('data','{"x":5}')+param('optional','null')+param('shorthand','2.3'))+'\n'+call(param('name','null'))+'<|im_end|>'
        x=parse(text,specs());self.assertEqual(x['content'],'I can check it.');self.assertEqual(len(x['tool_calls']),2)
        self.assertEqual(x['tool_calls'][0]['function']['arguments'],{'name':'001','count':7,'ok':True,'ratio':-0.25,'list':[1,'x',False],'data':{'x':5},'optional':None,'shorthand':2.3})
        self.assertEqual(x['tool_calls'][1]['function']['arguments']['name'],'null')
    def test_failures(self):
        for x in [call(param('count','true')),call(param('ratio','NaN')),call(param('ratio','1e999')),call(param('list','[1,]')),call(param('data','{"a":1,"a":2}')),call(param('unknown','x')),call(param('name','x')+param('name','y')),call(name='unknown'),call()+' trailing',call(param('name','<tool_call>')), '<tool_call>', '<think>private</think>']:
            with self.subTest(x=x):
                with self.assertRaises(ValueError): parse(x,specs())
    def test_missing_required_not_repaired(self):
        self.assertEqual(parse(call(),specs())['tool_calls'][0]['function']['arguments'],{})
    def test_schema_union(self): self.assertEqual(parse(call(param('optional','hello')),specs())['tool_calls'][0]['function']['arguments']['optional'],'hello')

if __name__=='__main__': unittest.main()
