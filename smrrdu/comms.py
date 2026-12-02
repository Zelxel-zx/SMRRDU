"""Comunicación entre agentes con actos de habla FIPA-ACL y pérdida de mensajes (E6)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

# Performativas usadas (subconjunto de FIPA-ACL)
INFORM = "inform"            # observaciones, creencia fusionada, tarea terminada
CFP = "cfp"                  # Contract-Net: llamado a propuestas
PROPOSE = "propose"
REFUSE = "refuse"
ACCEPT = "accept-proposal"
REJECT = "reject-proposal"
FAILURE = "failure"


@dataclass
class Message:
    performative: str
    sender: int
    receiver: int
    content: Any
    tick: int = 0


def _task(t) -> str:
    return f"{t[0]}:{t[1]}"


def describe(msg: Message) -> str:
    """Resumen legible del contenido de un mensaje (para los logs)."""
    c = msg.content if isinstance(msg.content, dict) else {}
    p = msg.performative
    if p == CFP:
        return "tareas=" + " ".join(_task(t[0]) for t in c.get("tasks", []))
    if p == PROPOSE:
        return "ofertas=" + " ".join(f"{_task(t)}@{u:.3f}" for t, u in c.get("offers", {}).items())
    if p == REFUSE:
        return "sin oferta"
    if p == REJECT:
        return "oferta no adjudicada"
    if p in (ACCEPT, FAILURE):
        return "tarea=" + _task(c["task"])
    if "commit" in c:
        return "commit=" + _task(c["commit"])
    if "done" in c:
        return "done=" + _task(c["done"])
    if "obs" in c:
        return f"observacion desde {c.get('pos')}"
    if "belief" in c:
        return "creencia fusionada del sector"
    if "peer_belief" in c:
        return "creencia del coordinador vecino"
    return ""


class MessageBus:
    def __init__(self, rng, p_loss: float, log: bool = False):
        self.rng = rng
        self.p_loss = p_loss
        self.inbox: dict[int, list[Message]] = defaultdict(list)
        self.sent = 0
        self.lost = 0
        self.by_type: dict[str, int] = defaultdict(int)
        self.log: list[dict] | None = [] if log else None

    def send(self, msg: Message) -> bool:
        """Entrega el mensaje salvo que se pierda. Devuelve True si llegó."""
        self.sent += 1
        self.by_type[msg.performative] += 1
        delivered = not (self.p_loss > 0 and self.rng.random() < self.p_loss)
        if self.log is not None:
            self.log.append({"tick": msg.tick, "performative": msg.performative, "sender": msg.sender,
                             "receiver": msg.receiver, "content": describe(msg), "delivered": int(delivered)})
        if not delivered:
            self.lost += 1
            return False
        self.inbox[msg.receiver].append(msg)
        return True

    def receive(self, agent_id: int) -> list[Message]:
        msgs = self.inbox.pop(agent_id, [])
        return msgs
