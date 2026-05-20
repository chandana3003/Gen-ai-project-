import httpx
import asyncio
import time

async def main():
    async with httpx.AsyncClient() as client:
        # Wait for server to be up
        for _ in range(5):
            try:
                resp = await client.get('http://localhost:8000/health')
                if resp.status_code == 200:
                    break
            except:
                await asyncio.sleep(1)
        
        start = time.time()
        resp = await client.post('http://localhost:8000/analyze', json={'query': 'Tell me about python', 'domain': 'tech'})
        total = time.time() - start
        print(f'First request took: {total:.2f}s')
        
        start = time.time()
        resp = await client.post('http://localhost:8000/analyze', json={'query': 'Tell me about python', 'domain': 'tech'})
        total = time.time() - start
        # Use cache
        print(f'Second request took: {total:.2f}s')

asyncio.run(main())
