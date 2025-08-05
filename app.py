import streamlit as st
import validators
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader,UnstructuredURLLoader

import os
from dotenv import load_dotenv
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

#setting up streamlit

st.set_page_config("Summarize Text for YT Video or Website URL",page_icon="🦅")
st.title("🦅 Langchain : Summarize YT Video or URL")
st.subheader("Summarize URL")

with st.sidebar:
    api_key = st.text_input("Enter Groq api key:",type="password")

generic_template = '''
Write a concise,clear and a short summary of the following text:{text}
'''
llm = ChatGroq(model="Gemma2-9b-It",groq_api_key = api_key)  
prompt = PromptTemplate(
    input_variables = ["text"],
    template=generic_template
)  

generic_url = st.text_input("Enter the URL",label_visibility="collapsed")  

if st.button("Summarize the contents from YT or Website"):
    if not api_key.strip() or not generic_url.strip():
        st.error("Please provide the required information")
    elif not validators.url(generic_url):
        st.error("Please provide a valid url")
    else:
        try:
            with st.spinner("Waiting..."):
                if "youtube.com" in generic_url:
                    loader = YoutubeLoader.from_youtube_url(generic_url)
                else:
                    loader = UnstructuredURLLoader(urls=[generic_url],ssl_verify = False,
                                                   headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"})
                docs = loader.load()
                chain = load_summarize_chain(llm,chain_type="stuff",prompt = prompt)
                summary = chain.run(docs)    
                st.success(summary)
        except Exception as e:
            st.error("An error occurred.")
            st.text(traceback.format_exc())



        

