from dotenv import load_dotenv
from langchain_core.messages import HumanMessage,SystemMessage,AIMessage
from langchain_groq import ChatGroq
from typing import TypedDict, Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_retries=1,
)

class AgentState(TypedDict):
    ticket: str
    categoria: Literal["bug","duda","feature"]
    prioridad: int
    borrador: str
    feedback: str
    intentos: int
    

class contratoclasificador(BaseModel):
    

            categoria: Literal["bug", "duda", "feature"] = Field(description="Categoria del ticket")
            prioridad: int = Field(description="Nivel de prioridad: 1 alta, 2 media y 3 baja")



"""class contratoredactor(BaseModel): Lo  acabe de comentar debido a que por regla general no se usa contrato si es para una sola variable la cual contendra texto
solo es recomendable para texto pequeño el structured
    

            borrador: str = Field(description="Borrador de la solución u propuesta")


"""

class ContratoAuditor(BaseModel):
      aprobado: bool = Field(description="Campo para decir False: si no se aprueba el borrador, True: Si se aprueba el borrador")
      razon: str = Field(description="Campo para definir la razón por la cual no cumple con lo que se requiere en general o solución especificas")

def clasificador(state: AgentState) -> dict:

    sys_prompt = SystemMessage(content="Eres experto clasificador de errores enfocado a tecnología y sistemas, clásifica el categoría del problema  y la prioridad ")

    human_msg = HumanMessage(content=state["ticket"])
    llm_structured_output = llm.with_structured_output(contratoclasificador)
    response = llm_structured_output.invoke([sys_prompt,human_msg])

    return {
           "categoria": response.categoria,
           "prioridad": response.prioridad
    }

def redactor(state: AgentState) -> dict:
    human_msg = HumanMessage(content=f"Ticket: {state['ticket']}")

    if state.get("feedback"):
          sys_prompt = SystemMessage(
            content=(
                f"Eres un experto técnico en programación y sistemas. Tu borrador anterior sobre un ticket "
                f"de categoría '{state.get('categoria')}' y prioridad '{state.get('prioridad')}' fue rechazado por auditoría.\n\n"
                f"Borrador anterior:\n{state.get('borrador')}\n\n"
                f"Correcciones obligatorias del auditor:\n{state.get('feedback')}\n\n"
                "Reescribe la solución técnica aplicando estrictamente estas correcciones."
            )
          )             
          response = llm.invoke([sys_prompt,human_msg])
             
          intentos = state.get("intentos", 0) + 1
          return {
                 "borrador": response.content,
                 "intentos": intentos
             }
    else:    
        sys_prompt = SystemMessage(content=f"Eres muy experto en parte ténica en programación y sistemas, Basado en el problema: {human_msg.content}, la categoria del problema: {state.get("categoria")}, y la prioridad: {state.get("prioridad")}, redacta una solución técnica o propuesta, si tienes algún tipo de duda o el problema no es especificado, devuelve la pregunta que tengas para resolver el problema de forma muy clara")
        
        response = llm.invoke([sys_prompt,human_msg])
        
        intentos = state.get("intentos", 0) + 1
        return {
            "borrador": response.content,
            "intentos": intentos
        }
def auditor(state: AgentState) -> Command[Literal["redactor", "aprobacion_humana"]]:
    human_msg = HumanMessage(
        content=f"Ticket original: {state['ticket']}\n\nBorrador a evaluar:\n{state['borrador']}"
    )
    sys_prompt = SystemMessage(
        content=(
            "Eres un auditor técnico extremadamente estricto. Evalúa el borrador de solución "
            "frente al ticket original y recházalo (aprobado=False) si cumple CUALQUIERA de estas fallas: "
            "1) Supera las 150 palabras. "
            "2) Asume o inventa lenguajes de programación, frameworks o bases de datos (como C#, Java, Node o SQL) que el usuario no mencionó en el ticket. "
            "3) No va directo al grano con pasos accionables de diagnóstico. "
            "Si rechazas el borrador, explica exactamente qué debe recortar o corregir en el campo 'razon'."
        )
    )

    llm_structured_output = llm.with_structured_output(ContratoAuditor)
    response = llm_structured_output.invoke([sys_prompt, human_msg])

    if response.aprobado or state["intentos"] >= 3:
        return Command(
            update={"feedback": "OK"},
            goto="aprobacion_humana"
        )
    else:
        return Command(
            update={"feedback": response.razon},
            goto="redactor"
        )


def aprobacion_humana(state: AgentState) -> dict:
     decision = interrupt({
          "mensaje": "Revisa el borrador antes de enviarlo",
          "borrador": state.get("borrador"),
          "categoria": state.get("categoria")
     })

     if decision:
          print("\n✅ Ticket aprobado y enviado al cliente.")
     else:
          print("\n❌ Borrador descartado por el operador.")

     return {}

      

      



    

builder = StateGraph(AgentState)

builder.add_node("clasificador", clasificador)
builder.add_node("redactor", redactor)
builder.add_node("auditor", auditor)
builder.add_node("aprobacion_humana", aprobacion_humana)


builder.add_edge(START, "clasificador")
builder.add_edge("clasificador", "redactor")
builder.add_edge("redactor", "auditor")
builder.add_edge("aprobacion_humana", END)


graph = builder.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "ticket_001"}}

resultado = graph.invoke({
    "ticket": "La API de pagos devuelve error 500 cuando el carrito tiene más de 10 items",
    "intentos": 0
}, config=config)

print("\n BORRADOR LISTO PARA REVISIÓN:")
print(resultado["borrador"])

respuesta = input("\n¿Aprobar envío? (s/n): ").strip().lower() == "s"
graph.invoke(Command(resume=respuesta), config=config)
print("Categoría:", resultado["categoria"])
print("Prioridad:", resultado["prioridad"])
print("Feedback:", resultado["feedback"])
print("Intentos:", resultado["intentos"])
print("\nBorrador:\n", resultado["borrador"])


















