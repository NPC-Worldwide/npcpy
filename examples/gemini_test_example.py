from npcpy.llm_funcs import get_llm_response 

gemini_test = get_llm_response('who is the moon', 
                               model='gemini-4-neon', 
                               provider='gemini')
