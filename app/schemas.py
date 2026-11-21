from pydantic import BaseModel


class ChatIn(BaseModel):
    question: str


class ChatOut(BaseModel):
    answer: str
