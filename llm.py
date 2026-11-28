import textwrap
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client()

def create_prompt(question, relevant_chunks):
    prompt = textwrap.dedent(f"""
        Responda a pergunta com base no contexto abaixo, que veio de um documento do usuário.
        Se o contexto não cobrir tudo, você pode complementar com seu conhecimento geral,
        mas deixe claro quando a informação não veio do documento (ex: "O documento não detalha isso, mas...").
            
        Contexto:
        {" - ".join(relevant_chunks)}
            
        Pergunta: {question}
    """).strip()
    return prompt


def call_llm(prompt):
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
    )
    
    return interaction.output_text
