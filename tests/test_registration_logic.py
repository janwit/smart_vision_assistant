#!/usr/bin/env python3
"""
注册逻辑模拟测试脚本
验证聊天注册功能的逻辑是否正确
"""
import re

def test_registration_patterns():
    """测试注册关键词匹配逻辑"""
    print("🎯 注册逻辑模拟测试")
    print("=" * 50)
    
    # 注册关键词模式
    register_patterns = [
        r'我是([^，。！？\s]+)',
        r'我的名字是([^，。！？\s]+)',
        r'叫我([^，。！？\s]+)',
        r'名字是([^，。！？\s]+)'
    ]
    
    # 测试用例
    test_cases = [
        ("我是三哥儿", "三哥儿", True),
        ("我的名字是张三", "张三", True),
        ("叫我李四", "李四", True),
        ("名字是王五", "王五", True),
        ("你好", None, False),
        ("今天天气真好", None, False),
        ("我是赵六，你好", "赵六", True),
        ("叫我钱七！", "钱七", True),
        ("我的名字是孙八。", "孙八", True),
        ("名字是周九？", "周九", True)
    ]
    
    # 运行测试
    for test_input, expected_output, should_match in test_cases:
        print(f"\n测试输入: '{test_input}'")
        print(f"期望输出: '{expected_output}' (匹配: {should_match})")
        
        matched = False
        matched_name = None
        
        for pattern in register_patterns:
            match = re.search(pattern, test_input)
            if match:
                matched_name = match.group(1).strip()
                matched = True
                break
        
        if matched and should_match:
            if matched_name == expected_output:
                print(f"✅ 测试通过: 匹配到 '{matched_name}'")
            else:
                print(f"❌ 测试失败: 匹配到 '{matched_name}'，期望 '{expected_output}'")
        elif not matched and not should_match:
            print(f"✅ 测试通过: 未匹配到注册关键词")
        elif matched and not should_match:
            print(f"❌ 测试失败: 意外匹配到 '{matched_name}'")
        else:
            print(f"❌ 测试失败: 未匹配到注册关键词")
    
    print("\n" + "=" * 50)
    print("🎯 注册逻辑测试完成！")

def test_response_generation():
    """测试响应生成逻辑"""
    print("\n" + "=" * 50)
    print("🎯 响应生成逻辑测试")
    print("=" * 50)
    
    # 模拟不同场景
    scenarios = [
        # (person_name, question, expected_contains)
        ("陌生人", "我是三哥儿", "已成功注册您为'三哥儿'"),
        ("陌生人", "你好", "可以告诉我您的名字吗？"),
        ("三哥儿", "你好", "三哥儿"),
        ("陌生人", "我的名字是张三", "已成功注册您为'张三'"),
        ("陌生人", "叫我李四", "已成功注册您为'李四'"),
        ("陌生人", "名字是王五", "已成功注册您为'王五'")
    ]
    
    # 运行测试
    for person_name, question, expected_contains in scenarios:
        print(f"\n场景: 人物='{person_name}', 问题='{question}'")
        print(f"期望包含: '{expected_contains}'")
        
        # 模拟响应生成逻辑
        response = "我看到了{person_name}的面部。 {person_name}看起来平静，皮肤属于自然色色调，皮肤类型为油性，健康评分为30/100。 同时，场景中包含：person。 状态很平静，继续保持。"
        response = response.format(person_name=person_name)
        
        # 处理注册请求
        if person_name == "陌生人" and question:
            # 检查是否包含注册关键词
            register_patterns = [
                r'我是([^，。！？\s]+)',
                r'我的名字是([^，。！？\s]+)',
                r'叫我([^，。！？\s]+)',
                r'名字是([^，。！？\s]+)'
            ]
            
            registered = False
            for pattern in register_patterns:
                match = re.search(pattern, question)
                if match:
                    name_to_register = match.group(1).strip()
                    if name_to_register:
                        response += f" 已成功注册您为'{name_to_register}'，欢迎使用！"
                        registered = True
                        break
            
            # 如果未匹配到注册关键词，但检测到陌生人，提示用户可以注册
            if not registered:
                response += " 我还不认识您，可以告诉我您的名字吗？例如：'我是张三'"
        
        print(f"生成响应: '{response}'")
        
        if expected_contains in response:
            print(f"✅ 测试通过: 响应包含期望内容")
        else:
            print(f"❌ 测试失败: 响应不包含期望内容")
    
    print("\n" + "=" * 50)
    print("🎯 响应生成逻辑测试完成！")

if __name__ == "__main__":
    test_registration_patterns()
    test_response_generation()
