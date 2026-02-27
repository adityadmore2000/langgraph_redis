# Redis & langgraph

This project demonstrates how LLM conversations can be persisted with redis, so it understands context.

### Setup
1. Initialize project: 
```
uv init
```
2. Install dependencies 
```
uv add langchain-ollama langchain-nomic langchain_openai langgraph langgraph-checkpoint-redis
```
3. Spin up `docker-compose.yml` with `sudo docker-compose up`
4. Access redis insight at port 5540
5. (optional) set up database in insight (for visualizing database)

|Field|	Value|
|-----|------|
|Host|	redis-database|
|Port|	6379|
|Database Alias|	My Local DB(just reference name)|