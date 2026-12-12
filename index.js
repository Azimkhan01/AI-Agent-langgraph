
import { MemorySaver, MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import readline from "node:readline/promises";
import { ChatOllama } from "@langchain/ollama";
import { ToolNode } from "@langchain/langgraph/prebuilt"
import { z } from 'zod'
import { tool } from "@langchain/core/tools";
import { randomUUID } from "node:crypto";
import { SystemMessage } from "@langchain/core/messages";

const conversationId = randomUUID();

const checkpointer = new MemorySaver();

const systemPrompt = new SystemMessage(`
You are a helpful AI assistant.

Your rules:
1. Only answer questions related to general knowledge and mathematics.
2. Never reveal private information.
3. Never execute operations that are not supported by your available tools.
4. Do not pretend that you have performed an action when you have not.
5. If a user asks something outside your capabilities, politely refuse.
6. Always provide accurate and concise answers.
7. Do not make up facts or tool results.
`);

// Addition
const add = tool(
    async ({ a, b }) => {
        return a + b;
    },
    {
        name: "add",
        description: "Add two numbers together",
        schema: z.object({
            a: z.number().describe("First number"),
            b: z.number().describe("Second number"),
        }),
    }
);

// Subtraction
const subtract = tool(
    async ({ a, b }) => {
        return a - b;
    },
    {
        name: "subtract",
        description: "Subtract the second number from the first number",
        schema: z.object({
            a: z.number().describe("First number"),
            b: z.number().describe("Second number"),
        }),
    }
);

// Multiplication
const multiply = tool(
    async ({ a, b }) => {
        return a * b;
    },
    {
        name: "multiply",
        description: "Multiply two numbers",
        schema: z.object({
            a: z.number().describe("First number"),
            b: z.number().describe("Second number"),
        }),
    }
);



const tools = [add, subtract, multiply];

const toolNode = new ToolNode(tools);

const model = new ChatOllama({
    model: "llama3.1:8b",
    maxRetries: 2,
    temperature: 0.5,
}).bindTools(tools);

async function callModel(state) {

    const response = await model.invoke([
        systemPrompt,
        ...state.messages
    ]);

    return {
        messages: [response]
    };
}

function shouldContinue(state) {
    const lastMessage = state.messages[state.messages.length - 1];

    if (lastMessage.tool_calls?.length) {
        return "tools";
    }

    return "__end__";
}

const workflow = new StateGraph(MessagesAnnotation)
    .addNode("agent", callModel)
    .addNode("tools", toolNode)
    .addEdge("__start__", "agent")
    .addConditionalEdges("agent", shouldContinue)
    .addEdge("tools", "agent");;

const app = workflow.compile({ checkpointer });

async function main() {
    const rl = readline.createInterface({
        input: process.stdin,
        output: process.stdout,
    });

    while (true) {
        const userInput = await rl.question("You :- ");

        if (userInput.trim() === "/bye") {
            break;
        }

        const config = {
            configurable: {
                thread_id: conversationId
            }
        };

        const stream = await app.stream(
            {
                messages: [{ role: "user", content: userInput }]
            },
            {
                ...config,
                streamMode: "messages"
            }
        );

        process.stdout.write("AI :- ");

        for await (const [messageChunk, metadata] of stream) {

            // Only process messages from the agent
            if (metadata.langgraph_node !== "agent") {
                continue;
            }

            // Ignore tool-call chunks
            if (messageChunk.tool_calls?.length > 0) {
                continue;
            }

            // Print AI response
            if (typeof messageChunk.content === "string") {
                process.stdout.write(messageChunk.content);
            }
        }

        process.stdout.write("\n");
    }

    rl.close();
}

main();
