from agent_core import health_assistant_app

test_narrative = """
我从昨天下午开始嗓子干痛，咽口水都疼，昨晚跟朋友聚餐喝了二两白酒，今天觉得身上发烫。
自己量了体温38.3度，对着镜子看嗓子感觉扁桃体有点肿、发红。
社区医院医生给我开了头孢克肟分散片，一天两次每次一片，再配个布洛芬退烧，先记录一下这次情况。
"""

if __name__ == "__main__":
    print(">>> 正在调用 Agent 整理个人健康记录...")
    config = {"configurable": {"thread_id": "session_001"}}
    res = health_assistant_app.invoke(
        {"profile_id": "P001", "user_narrative": test_narrative},
        config=config
    )

    print("\n=== 1. 调取的个人健康档案 ===")
    print(res["user_profile"])

    print("\n=== 2. 生成的健康记录 ===")
    print(res["symptom_log"].model_dump_json(indent=2))

    print("\n=== 3. ⚠️ 用药安全提醒 ===")
    for alert in res["risk_alerts"]:
        print(f"- {alert}")

    print("\n=== 4. 💡 建议补充记录 ===")
    for tip in res["tracking_suggestions"]:
        print(f"- {tip}")
