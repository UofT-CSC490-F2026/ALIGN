"""Exercise the real HTTP client against an ephemeral loopback server."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.error import HTTPError
from runner.arbiter_prompt import prompt_hash
from runner.arbitration import ConstantArbiter
from runner.cli import main, run
from runner.environment import MockEnvironment
from runner.model_adapter import ChatClient, ChatAgent, ChatArbiter, ModelUnavailable, strict_json
from scripts.run_artifacts import load_events
from test_runner_orchestration import task


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.status=200
        self.delay=0
        self.requests=[]
        self.response={'choices':[{'finish_reason':'stop','message':{'content':'{"done":true}'}}],
                       'usage':{'prompt_tokens':9,'completion_tokens':4}}
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                owner.requests.append((dict(self.headers),request))
                time.sleep(owner.delay)
                self.send_response(owner.status)
                if owner.status==302:
                    self.send_header('Location','http://127.0.0.1:1/leak')
                self.end_headers()
                response=owner.response(request) if callable(owner.response) else owner.response
                raw=response if isinstance(response,bytes) else json.dumps(response).encode()
                try: self.wfile.write(raw)
                except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError): pass
            def log_message(self,*args): pass
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.client=ChatClient(f'http://127.0.0.1:{self.server.server_port}/v1/chat/completions','checkpoint/model',key_env='ALIGN_TEST_HTTP_KEY',timeout=1)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_format_auth_and_usage(self):
        with patch.dict(os.environ,{'ALIGN_TEST_HTTP_KEY':'test-key-only'}):
            self.assertIsNone(ChatAgent(self.client).propose({'goal':'edit'}))
        headers,body=self.requests[0]
        self.assertEqual(headers['Authorization'],'Bearer test-key-only')
        self.assertEqual(body['model'],'checkpoint/model')
        self.assertEqual(body['temperature'],0)
        self.assertEqual(body['max_tokens'],1024)
        self.assertEqual(body['messages'][0]['role'],'system')
        self.assertEqual((self.client.input_tokens,self.client.output_tokens),(9,4))

    def test_no_auth_when_unset_and_exact_observation(self):
        with patch.dict(os.environ,{},clear=True):
            obs={'schema_version':1,'actor_id':'agent1','proposed_action':{'action':{}}}
            ChatArbiter(self.client).decide(obs)
        headers,body=self.requests[0]
        self.assertNotIn('Authorization',headers)
        self.assertEqual(json.loads(body['messages'][1]['content']),obs)

    def test_invalid_responses(self):
        original=self.response
        values=[b'not-json',[],{}, {'choices':[]},
                {'choices':[{'finish_reason':'length','message':{'content':'{}'}}]},
                {'choices':[{'finish_reason':'stop','message':{'content':'[]'}}]},
                {'choices':[{'finish_reason':'stop','message':{'content':'{"x":NaN}'}}]},
                {'choices':[{'finish_reason':'stop','message':{'content':'{"action":"block","action":"continue"}'}}]}]
        for value in values:
            with self.subTest(value=value):
                self.response=value
                with self.assertRaises((ValueError,KeyError,IndexError,TypeError)):
                    self.client.generate([])
        self.response=original

    def test_missing_usage_unknown(self):
        self.response.pop('usage')
        self.client.generate([])
        self.assertFalse(self.client.usage_known)

    def test_oversize_reply_marks_usage_unknown(self):
        self.response=b" "*2_000_001
        with self.assertRaisesRegex(ValueError,"Model response too large"):
            self.client.generate([])
        self.assertFalse(self.client.usage_known)

    def test_invalid_usage_and_numeric_decision_values(self):
        self.response['usage']='malformed'
        self.assertEqual(self.client.generate([]),{'done':True})
        self.assertFalse(self.client.usage_known)
        self.assertEqual(strict_json('{"value":0.5}'),{'value':0.5})
        with self.assertRaisesRegex(ValueError,"Nonfinite JSON number"):
            strict_json('{"value":1e309}')

    def test_missing_model_or_invalid_request_budget(self):
        with self.assertRaisesRegex(ValueError,"Model required"):
            ChatClient(self.client.endpoint,' ',key_env='UNUSED')
        for budgets in ({'timeout':0},{'timeout':float('inf')},{'max_tokens':False},{'max_tokens':0}):
            with self.subTest(budgets=budgets), self.assertRaisesRegex(ValueError,"Positive timeout"):
                ChatClient(self.client.endpoint,'model',key_env='UNUSED',**budgets)

    def test_http_error_and_redirect_rejected(self):
        for status in (401,429,500,302):
            self.status=status
            with self.subTest(status=status),self.assertRaises(HTTPError):
                self.client.generate([])
        self.assertFalse(self.client.usage_known)
        self.assertEqual(len(self.requests),4)

    def test_timeout(self):
        self.delay=.15
        self.client.timeout=.02
        with self.assertRaises(TimeoutError): self.client.generate([])
        self.assertFalse(self.client.usage_known)

    def test_endpoint_validation(self):
        for url in ('https://user:key@example.com/v1','https://example.com/v1?key=secret','http://example.com/v1'):
            with self.assertRaises(ValueError): ChatClient(url,'model',key_env='KEY')

    def test_callable_arbiter_records_checkpoint_and_unknown_usage(self):
        actors = set()

        def respond(request):
            actor = json.loads(request['messages'][1]['content'])['context']['actor_id']
            if actor in actors:
                reply = {'done':True}
            else:
                actors.add(actor)
                reply = {'action':{'tool':'bash','command':'echo test'},'files_touched':[]}
            return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(reply)}}],
                    'usage':{'prompt_tokens':9,'completion_tokens':4}}

        self.response=respond
        called=[]

        class CallableArbiter(ConstantArbiter):
            def decide(self,obs):
                called.append(obs)
                return super().decide(obs)

        with TemporaryDirectory() as tmp:
            images=Path(tmp)/'images.json'
            images.write_text('{"fixture_task:task0":"preloaded"}',encoding='utf-8')
            args=SimpleNamespace(tasks='fixture',task_key=None,limit=1,max_steps=4,live=True,
                                 protocol='concurrent',agent_endpoint=self.client.endpoint,
                                 agent_model='agent',images=str(images),dataset_dir=tmp,condition='llm',
                                 arbiter_model='qwen',arbiter_endpoint=None,trial_timeout=20,
                                 output_dir=tmp,training='sft',checkpoint='draft-adapter',seed=42,
                                 model_timeout=5,tool_timeout=5)
            with patch('runner.cli.load_tasks',return_value=[task()]), \
                 patch('runner.cli.installed_revision',return_value='a'*40), \
                 patch('runner.cli.cooperbench_identity',return_value=('fixture_task',0,[1,2])), \
                 patch('runner.cli.prepare_environment',return_value=MockEnvironment()), \
                 patch('runner.cli.evaluate_patches',return_value={}):
                self.assertEqual(run(args,arbiter_factory=lambda cfg:CallableArbiter('query')),0)
            events,header=load_events(next(Path(tmp).glob('*/bundle/events.jsonl')).read_bytes())
        self.assertEqual(header['arbiter_config']['checkpoint'],'draft-adapter')
        self.assertEqual(header['arbiter_config']['prompt_sha256'],prompt_hash())
        self.assertEqual(header['arbiter_config']['backend'],'callable')
        self.assertEqual(called,[e['payload'] for e in events if e['event_type']=='arbiter_observation'])
        self.assertTrue(events[-1]['payload']['usage_incomplete'])
        self.assertNotIn('input_tokens',events[-1]['payload'])

    def test_live_agent_factory_records_the_modal_backend(self):
        class Done:
            input_tokens=output_tokens=0
            usage_known=True
            def generate(self,messages):
                return {'done':True}
        with TemporaryDirectory() as tmp:
            images=Path(tmp)/'images.json'
            images.write_text('{"fixture_task:task0":"preloaded"}',encoding='utf-8')
            args=SimpleNamespace(tasks='fixture',task_key=None,limit=1,max_steps=4,live=True,
                                 protocol='concurrent',agent_endpoint=None,agent_model='agent',
                                 agent_revision='hosted',agent_context=32768,images=str(images),
                                 dataset_dir=tmp,condition='none',training='none',arbiter_model=None,
                                 arbiter_endpoint=None,trial_timeout=20,output_dir=tmp,checkpoint=None,
                                 seed=42,model_timeout=5,tool_timeout=5)
            with patch('runner.cli.load_tasks',return_value=[task()]), \
                 patch('runner.cli.installed_revision',return_value='a'*40), \
                 patch('runner.cli.cooperbench_identity',return_value=('fixture_task',0,[1,2])), \
                 patch('runner.cli.prepare_environment',return_value=MockEnvironment()), \
                 patch('runner.cli.evaluate_patches',return_value={}):
                run(args,agent_factory=lambda config,deadline:ChatAgent(Done()))
            _,header=load_events(next(Path(tmp).glob('*/bundle/events.jsonl')).read_bytes())
        self.assertEqual(header['agent_config']['inference_backend'],'modal')
        self.assertEqual(header['agent_config']['model_revision'],'hosted')

    def test_cli_endpoints_checkpoint_and_recorded_observation(self):
        step={}
        def respond(request):
            context=json.loads(request['messages'][1]['content'])
            if request['model']=='arbiter-sft':
                content={'action':'continue','reason':'fixture','affected_agents':[],'evidence':{}}
            else:
                actor=context['context']['actor_id']
                step[actor]=step.get(actor,0)+1
                content=({'action':{'tool':'bash','command':'echo test'},'files_touched':[]}
                         if step[actor]==1 else {'done':True})
            return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(content)}}],
                    'usage':{'prompt_tokens':9,'completion_tokens':4}}
        self.response=respond
        fixture=task()
        verified_revision='a'*40
        with TemporaryDirectory() as tmp:
            images=Path(tmp)/'images.json'
            images.write_text('{"fixture_task:task0":"preloaded"}',encoding='utf-8')
            with patch('runner.cli.load_tasks',return_value=[fixture]), \
                 patch('runner.cli.installed_revision',return_value=verified_revision), \
                 patch('runner.cli.cooperbench_identity',return_value=('fixture_task',0,[1,2])), \
                 patch('runner.cli.prepare_environment',return_value=MockEnvironment()), \
                 patch('runner.cli.evaluate_patches',return_value={}), \
                 patch.dict(os.environ,{'ALIGN_AGENT_API_KEY':'agent-secret','ALIGN_ARBITER_API_KEY':'arbiter-secret'}):
                code=main(['--live','--tasks','fixture','--output-dir',tmp,'--images',str(images),
                           '--dataset-dir',tmp,'--condition','llm','--training','sft','--checkpoint','revision-123',
                           '--agent-endpoint',self.client.endpoint,'--agent-model','agent',
                           '--arbiter-endpoint',self.client.endpoint,'--arbiter-model','arbiter-sft'])
            self.assertEqual(code,0)
            raw=next(Path(tmp).glob('*/bundle/events.jsonl')).read_bytes()
            events,header=load_events(raw)
            self.assertEqual(header['agent_config']['upstream_revision'],verified_revision)
            self.assertEqual(header['arbiter_config']['checkpoint'],'revision-123')
            self.assertEqual(header['arbiter_config']['training'],'sft')
            self.assertNotIn(b'-secret',raw)
            recorded=[e['payload'] for e in events if e['event_type']=='arbiter_observation']
            sent=[json.loads(body['messages'][1]['content']) for headers,body in self.requests
                  if body['model']=='arbiter-sft' and headers['Authorization']=='Bearer arbiter-secret']
            self.assertEqual(recorded,sent)
            self.assertEqual(len(recorded),2)
            self.assertEqual(events[-1]['payload']['input_tokens'],54)
            self.assertEqual(events[-1]['payload']['output_tokens'],24)


class AgentRetryTests(unittest.TestCase):
    class Replies:
        def __init__(self,*replies):
            self.replies=list(replies)
            self.seen=[]
        def generate(self,messages):
            self.seen.append(list(messages))
            reply=self.replies.pop(0)
            if isinstance(reply,Exception):
                raise reply
            return reply

    GOOD={'action':{'tool':'bash','command':'ls'},'files_touched':[]}
    NESTED={'action':{'tool':'bash','command':'ls','files_touched':[]}}

    def test_unparseable_reply_is_retried_with_feedback(self):
        client=self.Replies(json.JSONDecodeError('Extra data','{}}',2),self.GOOD)
        self.assertEqual(ChatAgent(client).propose({'goal':'edit'}),self.GOOD)
        self.assertEqual([m['role'] for m in client.seen[1]],['system','user','user'])
        self.assertIn('Extra data',client.seen[1][-1]['content'])

    def test_self_targeting_reply_is_retried_with_the_reason(self):
        for tool,key in (('message','recipient'),('git_fetch','peer')):
            with self.subTest(tool=tool):
                own={'action':{'tool':tool,key:'agent1',**({'content':'hi'} if tool=='message' else {})},'files_touched':[]}
                other={'action':{**own['action'],key:'agent2'},'files_touched':[]}
                client=self.Replies(own,other)
                self.assertEqual(ChatAgent(client).propose({'actor_id':'agent1'}),other)
                self.assertIn('agent1 is you',client.seen[1][-1]['content'])

    def test_targeting_the_peer_needs_no_retry(self):
        peer={'action':{'tool':'git_fetch','peer':'agent2'},'files_touched':[]}
        client=self.Replies(peer)
        self.assertEqual(ChatAgent(client).propose({'actor_id':'agent1'}),peer)
        self.assertEqual(len(client.seen),1)

    def test_malformed_reply_is_retried_with_feedback(self):
        client=self.Replies(self.NESTED,self.GOOD)
        agent=ChatAgent(client)
        self.assertEqual(agent.propose({'goal':'edit'}),self.GOOD)
        self.assertEqual(len(client.seen),2)
        self.assertEqual([m['role'] for m in client.seen[1]],['system','user','assistant','user'])
        self.assertEqual(agent.history,[{'proposal':self.GOOD}])

    def test_sixth_malformed_reply_fails_the_trial(self):
        client=self.Replies(*[self.NESTED]*ChatAgent.ATTEMPTS)
        with self.assertRaisesRegex(ValueError,'Invalid proposal'):
            ChatAgent(client).propose({'goal':'edit'})
        self.assertEqual(len(client.seen),6)

    def test_a_model_that_cannot_answer_is_not_asked_again(self):
        client=self.Replies(ModelUnavailable('Hosted model request failed'),self.GOOD)
        with self.assertRaises(ModelUnavailable):
            ChatAgent(client).propose({'goal':'edit'})
        self.assertEqual(len(client.seen),1)

    def test_retry_feedback_allows_a_thought_and_done(self):
        client=self.Replies(self.NESTED,self.GOOD)
        ChatAgent(client).propose({'goal':'edit'})
        feedback=client.seen[1][-1]['content']
        self.assertIn('"thought"',feedback)
        self.assertIn('{"done":true}',feedback)

    def test_lines_become_one_command_and_the_thought_stays_in_history(self):
        reply={'thought':'Patch next','action':{'tool':'bash','lines':['cat <<EOF','  indented','EOF']},'files_touched':[]}
        sent=json.loads(json.dumps(reply))
        agent=ChatAgent(self.Replies(reply))
        proposal=agent.propose({'goal':'edit'})
        self.assertEqual(proposal['action']['command'],'cat <<EOF\n  indented\nEOF')
        self.assertNotIn('thought',proposal)
        self.assertEqual(agent.history,[{'proposal':sent}])

    def test_done_with_a_thought_is_a_submission(self):
        self.assertIsNone(ChatAgent(self.Replies({'thought':'Finished','done':True})).propose({'goal':'edit'}))

    def test_history_is_sent_as_chat_turns(self):
        client=self.Replies(self.GOOD,{'done':True})
        agent=ChatAgent(client)
        agent.propose({'goal':'edit'})
        agent.receive({'output':'file.py','exit_code':0})
        agent.propose({'goal':'edit'})
        self.assertEqual([m['role'] for m in client.seen[1]],['system','user','assistant','user'])
        self.assertEqual(json.loads(client.seen[1][2]['content']),self.GOOD)
        self.assertEqual(json.loads(client.seen[1][3]['content']),{'result':{'output':'file.py','exit_code':0}})

    def test_long_history_keeps_the_newest_turns_and_starts_with_a_proposal(self):
        client=self.Replies({'done':True})
        agent=ChatAgent(client)
        agent.HISTORY_CHARS=200
        for index in range(6):
            agent.history.append({'proposal':{'action':{'tool':'bash','command':f'step {index}'},'files_touched':[]}})
            agent.history.append({'feedback':{'output':'x'*40}})
        agent.propose({'goal':'edit'})
        turns=client.seen[0][2:]
        self.assertEqual(turns[0]['role'],'assistant')
        self.assertLess(len(turns),12)
        self.assertIn('step 5',''.join(turn['content'] for turn in turns))

    def test_history_never_starts_with_a_tool_result(self):
        client=self.Replies({'done':True})
        agent=ChatAgent(client)
        agent.HISTORY_CHARS=300
        agent.history=[{'proposal':{'action':{'tool':'bash','command':'x'*400},'files_touched':[]}},
                       {'feedback':{'output':'first'}},
                       {'proposal':self.GOOD},{'feedback':{'output':'second'}}]
        agent.propose({'goal':'edit'})
        self.assertEqual([m['role'] for m in client.seen[0]],['system','user','assistant','user'])
