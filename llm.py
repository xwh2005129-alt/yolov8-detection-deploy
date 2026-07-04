import base64
from zai import ZhipuAiClient
import os

def encode_image(Path):
    return base64.b64encode(Path).decode('utf-8')


client=ZhipuAiClient(api_key=os.getenv("ZHIPUAI_API_KEY","")) 

def output(Path,text):
    base64_image = encode_image(Path)

    response = client.chat.completions.create(
        model="glm-4.6v",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"你是工业视觉检测助手。根据下方检测 JSON 和图像，用中文简要描述目标类别与数量。规则：只描述 JSON 中 detections 里出现的 class_name，不要编造未出现的类别；若 detections 为空，明确说「未检测到目标」。不要输出坐标数字。\n{text}"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ]
    )

    return response.choices[0].message.content