"""Remove the four places where OpenCV.js builds functions from strings (Emscripten embind), so the
page can run under a Content-Security-Policy without 'unsafe-eval'. Same behaviour, plain closures."""
import re,sys
p=sys.argv[1]; s=open(p,encoding='utf-8').read()
i=s.index('function __emval_get_method_caller') if 'function __emval_get_method_caller' in s else -1
def fn(name,new):
    global s
    a=s.index('function '+name+'('); k=s.index('{',a); d=0; q=None; j=k
    while True:                                  # find the matching brace, skipping strings
        c=s[j]
        if q:
            if c=='\\': j+=1
            elif c==q: q=None
        elif c in '"\'': q=c
        elif c=='{': d+=1
        elif c=='}':
            d-=1
            if d==0: break
        j+=1
    s=s[:a]+new+s[j+1:]
fn('createNamedFunction','function createNamedFunction(name,body){name=makeLegalFunctionName(name);var f=function(){return body.apply(this,arguments)};Object.defineProperty(f,"name",{value:name});return f}')
fn('makeDynCaller','function makeDynCaller(dynCall){return function(){var a=[rawFunction];for(var i=0;i<arguments.length;i++)a.push(arguments[i]);return dynCall.apply(null,a)}}')
fn('craftInvokerFunction','''function craftInvokerFunction(humanName,argTypes,classType,cppInvokerFunc,cppTargetFunc){var argCount=argTypes.length;if(argCount<2){throwBindingError("argTypes array size mismatch! Must at least get return value and 'this' types!")}var isMethod=argTypes[1]!==null&&classType!==null;var needsStack=false;for(var i=1;i<argCount;++i){if(argTypes[i]!==null&&argTypes[i].destructorFunction===undefined){needsStack=true;break}}var returns=argTypes[0].name!=="void";var expected=argCount-2;return createNamedFunction(humanName,function(){if(arguments.length!==expected){throwBindingError("function "+humanName+" called with "+arguments.length+" arguments, expected "+expected+" args!")}var stack=needsStack?[]:null;var wired=[cppTargetFunc];if(isMethod)wired.push(argTypes[1].toWireType(stack,this));for(var i=0;i<expected;++i)wired.push(argTypes[i+2].toWireType(stack,arguments[i]));var rv=cppInvokerFunc.apply(null,wired);if(needsStack){runDestructors(stack)}else{var w=1;for(var i=isMethod?1:2;i<argCount;++i,++w){if(argTypes[i].destructorFunction!==null)argTypes[i].destructorFunction(wired[w])}}if(returns)return argTypes[0].fromWireType(rv)})}''')
if i>=0:
    fn('__emval_get_method_caller','function __emval_get_method_caller(argCount,argTypes){var types=__emval_lookupTypes(argCount,argTypes);var retType=types[0];return __emval_addMethodCaller(function(handle,name,destructors,args){var a=[],offset=0;for(var i=1;i<argCount;++i){a.push(types[i].readValueFromPointer(args+offset));offset+=types[i]["argPackAdvance"]}var rv=handle[name].apply(handle,a);for(var i=1;i<argCount;++i){if(types[i]["deleteObject"])types[i].deleteObject(a[i-1])}if(!retType.isVoid)return retType.toWireType(destructors,rv)})}')
open(p,'w',encoding='utf-8').write('/* OpenCV.js 4.10.0 (@techstark/opencv-js, Apache-2.0). Modified: functions built from strings replaced by closures, see scripts/patch_opencv_csp.py */\n'+s)
left = len(re.findall(r'new Function|new_\(Function', s)); print('left:', left); sys.exit(1 if left else 0)
