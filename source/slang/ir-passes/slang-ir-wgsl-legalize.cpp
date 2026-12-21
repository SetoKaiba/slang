#include "slang-ir-wgsl-legalize.h"

#include "slang-ir-legalize-binary-operator.h"
#include "slang-ir-legalize-global-values.h"
#include "slang-ir-legalize-varying-params.h"
#include "slang-ir-specialize-address-space.h"
#include "slang/ir/slang-ir-insts.h"
#include "slang/ir/slang-ir-layout.h"
#include "slang/ir/slang-ir-util.h"
#include "slang/ir/slang-ir.h"
#include "slang/slang-rich-diagnostics.h"

namespace Slang
{

// Returns true if the `argIndex`-th parameter of `call`'s callee is passed with
// copy-in/out (`out`/`inout`) semantics. Such an argument may be bridged through a
// `function`-space temporary, whereas a `ref`/borrow parameter aliases the caller's
// object (e.g. `workgroupUniformLoad` on groupshared memory) and must receive the
// real pointer. Returns false when the callee signature is unavailable, so an
// argument of unknown mode is left untouched.
static bool paramHasCopyInOutSemantics(IRCall* call, UInt argIndex)
{
    auto funcType = as<IRFuncType>(call->getCallee()->getFullType());
    if (!funcType || argIndex >= funcType->getParamCount())
        return false;
    auto paramType = funcType->getParamType(argIndex);
    return as<IROutParamType>(paramType) || as<IRBorrowInOutParamType>(paramType);
}

static void legalizeCall(IRCall* call)
{
    // WGSL does not allow forming a pointer to a sub part of a composite value.
    // For example, if we have
    // ```
    // struct S { float x; float y; };
    // void foo(inout float v) { v = 1.0f; }
    // void main() { S s; foo(s.x); }
    // ```
    // The call to `foo(s.x)` is illegal in WGSL because `s.x` is a sub part of `s`.
    // And trying to form `&s.x` in WGSL is illegal.
    // To work around this, we will create a local variable to hold the sub part of
    // the composite value.
    // And then pass the local variable to the function.
    // After the call, we will write back the local variable to the sub part of the
    // composite value.
    //
    IRBuilder builder(call);
    builder.setInsertBefore(call);
    struct WritebackPair
    {
        IRInst* dest;
        IRInst* value;
    };
    ShortList<WritebackPair> pendingWritebacks;

    for (UInt i = 0; i < call->getArgCount(); i++)
    {
        auto arg = call->getArg(i);
        auto ptrType = as<IRPtrTypeBase>(arg->getDataType());
        if (!ptrType)
            continue;

        // User buffer pointers (BDA pointers lowered via ResourceTable storage_buffer) are passed
        // by value rather than as stack references. Skip bridging them through function-space
        // temporaries.
        if (isUserPointerType(ptrType) || ptrType->getAddressSpace() == AddressSpace::UserPointer)
            continue;

        auto argOp = arg->getOp();

        // A by-ref `Param` and a block-local `Var` are already in the `function` address
        // space, so they can be passed to a `ptr<function, T>` parameter directly.
        if (argOp == kIROp_Param)
            continue;
        if (argOp == kIROp_Var && as<IRBlock>(arg->getParent()))
            continue;

        // A module-scope object (`GlobalVar`/`GlobalParam`, or a `Var` outside a block)
        // lives in a module-scope space such as `private`. Passing it directly to a
        // `ptr<function, T>` (`out`/`inout`) parameter is the address-space mismatch WGSL
        // rejects (#12173), so bridge it through the copy-in/out temp below. A `ref`/borrow
        // parameter instead aliases the caller's real object (e.g. `workgroupUniformLoad`
        // on groupshared memory), so it must keep receiving that object directly.
        if (argOp == kIROp_Var || argOp == kIROp_GlobalVar || argOp == kIROp_GlobalParam)
        {
            if (!paramHasCopyInOutSemantics(call, i))
                continue;
        }
        // Otherwise the argument is a pointer to a sub-part of a composite value (e.g.
        // `s.x`), which WGSL cannot address directly — bridge it unconditionally, as before.

        // Create a local variable to hold the input argument.
        auto var = builder.emitVar(ptrType->getValueType(), AddressSpace::Function);

        // Store the input argument into the local variable.
        builder.emitStore(var, builder.emitLoad(arg));
        builder.replaceOperand(call->getArgs() + i, var);
        pendingWritebacks.add({arg, var});
    }

    // Perform writebacks after the call.
    builder.setInsertAfter(call);
    for (auto& pair : pendingWritebacks)
    {
        builder.emitStore(pair.dest, builder.emitLoad(pair.value));
    }
}

static void legalizeFunc(IRFunc* func)
{
    // Insert casts to convert integer return types
    auto funcReturnType = func->getResultType();
    if (isIntegralType(funcReturnType))
    {
        for (auto block : func->getBlocks())
        {
            if (auto returnInst = as<IRReturn>(block->getTerminator()))
            {
                auto returnedValue = returnInst->getOperand(0);
                auto returnedValueType = returnedValue->getDataType();
                if (isIntegralType(returnedValueType))
                {
                    IRBuilder builder(returnInst);
                    builder.setInsertBefore(returnInst);
                    auto newOp = builder.emitCast(funcReturnType, returnedValue);
                    builder.replaceOperand(returnInst->getOperands(), newOp);
                }
            }
        }
    }
}

static void legalizeSwitch(IRSwitch* switchInst)
{
    // WGSL Requires all switch statements to contain a default case.
    // If the switch statement does not contain a default case, we will add one.
    if (switchInst->getDefaultLabel() != switchInst->getBreakLabel())
        return;
    IRBuilder builder(switchInst);
    auto defaultBlock = builder.createBlock();
    builder.setInsertInto(defaultBlock);
    builder.emitBranch(switchInst->getBreakLabel());
    defaultBlock->insertBefore(switchInst->getBreakLabel());
    List<IRInst*> cases;
    for (UInt i = 0; i < switchInst->getCaseCount(); i++)
    {
        cases.add(switchInst->getCaseValue(i));
        cases.add(switchInst->getCaseLabel(i));
    }
    builder.setInsertBefore(switchInst);
    auto newSwitch = builder.emitSwitch(
        switchInst->getCondition(),
        switchInst->getBreakLabel(),
        defaultBlock,
        (UInt)cases.getCount(),
        cases.getBuffer());
    switchInst->transferDecorationsTo(newSwitch);
    switchInst->removeAndDeallocate();
}

static void processInst(IRInst* inst, TargetProgram* targetProgram, DiagnosticSink* sink)
{
    switch (inst->getOp())
    {
    case kIROp_Call:
        legalizeCall(static_cast<IRCall*>(inst));
        break;

    case kIROp_Switch:
        legalizeSwitch(as<IRSwitch>(inst));
        break;

    // For all binary operators, make sure both side of the operator have the same type
    // (vector-ness and matrix-ness).
    case kIROp_Add:
    case kIROp_Sub:
    case kIROp_Mul:
    case kIROp_Div:
    case kIROp_FRem:
    case kIROp_IRem:
    case kIROp_And:
    case kIROp_Or:
    case kIROp_BitAnd:
    case kIROp_BitOr:
    case kIROp_BitXor:
    case kIROp_Lsh:
    case kIROp_Rsh:
    case kIROp_Eql:
    case kIROp_Neq:
    case kIROp_Greater:
    case kIROp_Less:
    case kIROp_Geq:
    case kIROp_Leq:
        legalizeBinaryOp(inst, sink, targetProgram);
        break;

    case kIROp_Func:
        legalizeFunc(static_cast<IRFunc*>(inst));
        [[fallthrough]];
    default:
        for (auto child : inst->getModifiableChildren())
        {
            processInst(child, targetProgram, sink);
        }
    }
}

struct GlobalInstInliningContext : public GlobalInstInliningContextGeneric
{
    bool isLegalGlobalInstForTarget(IRInst* inst) override
    {
        switch (inst->getOp())
        {
        case kIROp_MakeStruct:
        case kIROp_MakeArray:
        case kIROp_MakeArrayFromElement:
        case kIROp_MakeVector:
        case kIROp_MakeMatrix:
        case kIROp_MakeMatrixFromScalar:
        case kIROp_MakeVectorFromScalar:
            return true;
        default:
            break;
        }
        // The global instructions that are generically considered legal are fine for
        // WGSL.
        return false;
    }

    bool isInlinableGlobalInstForTarget(IRInst* /* inst */) override
    {
        // The global instructions that are generically considered inlineable are fine
        // for WGSL.
        return false;
    }

    bool shouldBeInlinedForTarget(IRInst* /* user */) override
    {
        // WGSL doesn't do any extra inlining beyond what is generically done by default.
        return false;
    }

    IRInst* getOutsideASM(IRInst* beforeInst) override
    {
        // Not needed for WGSL, check e.g. the SPIR-V case to see why this is used.
        return beforeInst;
    }
};

static void legalizeSubpassInputsForWGSL(
    IRModule* module,
    DiagnosticSink* sink,
    List<EntryPointInfo>& entryPoints)
{
    List<IRGlobalParam*> subpassGlobals;
    for (auto inst : module->getGlobalInsts())
    {
        if (auto globalParam = as<IRGlobalParam>(inst))
        {
            if (as<IRSubpassInputType>(globalParam->getDataType()))
                subpassGlobals.add(globalParam);
        }
    }

    ShortList<IRFunc*> entryPointsToFix;
    for (auto globalParam : subpassGlobals)
    {
        auto subpassType = as<IRSubpassInputType>(globalParam->getDataType());
        auto elementType = subpassType->getElementType();

        HashSet<IRFunc*> fragmentUsers;
        bool hasNonDecorationUse = false;
        bool hasNonFragmentEntryPointParam = false;
        for (auto use = globalParam->firstUse; use; use = use->nextUse)
        {
            if (as<IRDecoration>(use->getUser()))
                continue;
            hasNonDecorationUse = true;
            auto pf = getParentFunc(use->getUser());
            if (!pf)
                continue;
            for (auto& ep : entryPoints)
                if (ep.entryPointFunc == pf &&
                    ep.entryPointDecor->getProfile().getStage() == Stage::Fragment)
                    fragmentUsers.add(pf);
        }
        if (auto entryPointParamDecor = globalParam->findDecoration<IREntryPointParamDecoration>())
        {
            if (auto func = as<IRFunc>(entryPointParamDecor->getEntryPoint()))
            {
                bool isFragment = false;
                for (auto& ep : entryPoints)
                {
                    if (ep.entryPointFunc == func &&
                        ep.entryPointDecor->getProfile().getStage() == Stage::Fragment)
                    {
                        isFragment = true;
                        break;
                    }
                }
                if (isFragment)
                    fragmentUsers.add(func);
                else
                    hasNonFragmentEntryPointParam = true;
            }
        }
        if (fragmentUsers.getCount() == 0)
        {
            if (!hasNonDecorationUse && !hasNonFragmentEntryPointParam)
            {
                globalParam->removeAndDeallocate();
                continue;
            }
            sink->diagnose(Diagnostics::SubpassInputUsedOutsideEntryPoint{
                .location = getDiagnosticPos(globalParam)});
            continue;
        }

        if (subpassType->isMultisample())
        {
            sink->diagnose(Diagnostics::UnsupportedTargetIntrinsic{
                .operation = "Multisampled SubpassInput",
                .location = getDiagnosticPos(globalParam)});
        }

        IRIntegerValue attachmentIndex = 0;
        if (auto layoutDecor = globalParam->findDecoration<IRLayoutDecoration>())
        {
            if (auto varLayout = as<IRVarLayout>(layoutDecor->getLayout()))
            {
                if (auto offsetAttr =
                        varLayout->findOffsetAttr(LayoutResourceKind::InputAttachmentIndex))
                {
                    attachmentIndex = offsetAttr->getOffset();
                }
            }
        }

        Dictionary<IRFunc*, IRInst*> paramPerEntryPoint;
        IRBuilder builder(module);
        for (auto entryPointFunc : fragmentUsers)
        {
            auto firstBlock = entryPointFunc->getFirstBlock();
            if (!firstBlock)
                continue;

            auto newParam = builder.createParam(elementType);
            auto firstOrdinary = firstBlock->getFirstOrdinaryInst();
            if (firstOrdinary)
                newParam->insertBefore(firstOrdinary);
            else
                newParam->insertAtEnd(firstBlock);

            StringBuilder colorStr;
            colorStr << "color(" << Int(attachmentIndex) << ")";
            String colorString = colorStr.produceString();
            builder.addTargetSystemValueDecoration(newParam, colorString.getUnownedSlice());

            if (auto nameHint = globalParam->findDecoration<IRNameHintDecoration>())
                builder.addNameHintDecoration(newParam, nameHint->getName());

            paramPerEntryPoint[entryPointFunc] = newParam;
            if (entryPointsToFix.indexOf(entryPointFunc) == -1)
                entryPointsToFix.add(entryPointFunc);
        }

        IRUse* nextUse = nullptr;
        for (IRUse* use = globalParam->firstUse; use; use = nextUse)
        {
            nextUse = use->nextUse;
            auto user = use->getUser();

            if (as<IRDecoration>(user))
                continue;

            auto parentFunc = getParentFunc(user);
            IRInst* newParam = nullptr;
            if (parentFunc)
                paramPerEntryPoint.tryGetValue(parentFunc, newParam);

            if (!newParam)
            {
                sink->diagnose(Diagnostics::SubpassInputUsedOutsideEntryPoint{
                    .location = getDiagnosticPos(user)});
                if (auto resultType = user->getDataType())
                {
                    IRBuilder localBuilder(user);
                    localBuilder.setInsertBefore(user);
                    user->replaceUsesWith(localBuilder.getPoison(resultType));
                }
                user->removeAndDeallocate();
                continue;
            }

            if (user->getOp() == kIROp_SubpassLoad)
            {
                auto subpassLoad = as<IRSubpassLoad>(user);
                if (subpassLoad->getSample() && !subpassType->isMultisample())
                {
                    sink->diagnose(Diagnostics::UnsupportedTargetIntrinsic{
                        .operation = "Multisampled SubpassLoad",
                        .location = getDiagnosticPos(user)});
                }
                user->replaceUsesWith(newParam);
                user->removeAndDeallocate();
                continue;
            }
            sink->diagnose(
                Diagnostics::SubpassInputUsedOutsideEntryPoint{.location = getDiagnosticPos(user)});
            if (auto resultType = user->getDataType())
            {
                IRBuilder localBuilder(user);
                localBuilder.setInsertBefore(user);
                user->replaceUsesWith(localBuilder.getPoison(resultType));
            }
            user->removeAndDeallocate();
        }

        globalParam->removeAndDeallocate();
    }

    for (auto func : entryPointsToFix)
        fixUpFuncType(func);
}

void legalizeIRForWGSL(IRModule* module, TargetProgram* targetProgram, DiagnosticSink* sink)
{
    List<EntryPointInfo> entryPoints;
    for (auto inst : module->getGlobalInsts())
    {
        IRFunc* const func{as<IRFunc>(inst)};
        if (!func)
            continue;
        IREntryPointDecoration* const entryPointDecor =
            func->findDecoration<IREntryPointDecoration>();
        if (!entryPointDecor)
            continue;
        EntryPointInfo info;
        info.entryPointDecor = entryPointDecor;
        info.entryPointFunc = func;
        entryPoints.add(info);
    }

    legalizeSubpassInputsForWGSL(module, sink, entryPoints);

    legalizeEntryPointVaryingParamsForWGSL(module, sink, entryPoints);

    // Go through every instruction in the module and legalize them as needed.
    processInst(module->getModuleInst(), targetProgram, sink);

    // Some global insts are illegal, e.g. function calls.
    // We need to inline and remove those.
    GlobalInstInliningContext().inlineGlobalValuesAndRemoveIfUnused(module);
}

struct WGSLAddressSpaceAssigner : InitialAddressSpaceAssigner
{
    virtual bool tryAssignAddressSpace(IRInst* inst, AddressSpace& outAddressSpace) override
    {
        switch (inst->getOp())
        {
        case kIROp_Var:
            if (as<IRBlock>(inst->getParent()))
                outAddressSpace = AddressSpace::Function;
            else
                outAddressSpace = AddressSpace::ThreadLocal;
            return true;
        case kIROp_RWStructuredBufferGetElementPtr:
            outAddressSpace = AddressSpace::Global;
            return true;
        case kIROp_Load:
            {
                auto addrSpace = getAddressSpaceFromVarType(inst->getDataType());
                if (addrSpace != AddressSpace::Generic)
                {
                    outAddressSpace = addrSpace;
                    return true;
                }
            }
            return false;
        default:
            return false;
        }
    }

    virtual AddressSpace getAddressSpaceFromVarType(IRInst* type) override
    {
        if (as<IRUniformParameterGroupType>(type))
        {
            return AddressSpace::Uniform;
        }
        if (as<IRByteAddressBufferTypeBase>(type))
        {
            return AddressSpace::Global;
        }
        if (as<IRHLSLStructuredBufferTypeBase>(type))
        {
            return AddressSpace::Global;
        }
        if (as<IRGLSLShaderStorageBufferType>(type))
        {
            return AddressSpace::Global;
        }
        if (auto ptrType = as<IRPtrTypeBase>(type))
        {
            if (ptrType->hasAddressSpace())
                return ptrType->getAddressSpace();
            return AddressSpace::Generic;
        }
        return AddressSpace::Generic;
    }

    virtual AddressSpace getLeafInstAddressSpace(IRInst* inst) override
    {
        if (as<IRGroupSharedRate>(inst->getRate()))
            return AddressSpace::GroupShared;
        switch (inst->getOp())
        {
        case kIROp_RWStructuredBufferGetElementPtr:
            return AddressSpace::Global;
        case kIROp_Var:
            if (as<IRBlock>(inst->getParent()))
                return AddressSpace::Function;
            else
                return AddressSpace::ThreadLocal;
            break;
        default:
            break;
        }
        auto type = unwrapAttributedType(inst->getDataType());
        if (!type)
            return AddressSpace::Generic;
        return getAddressSpaceFromVarType(type);
    }
};

void specializeAddressSpaceForWGSL(IRModule* module)
{
    WGSLAddressSpaceAssigner wgslAddressSpaceAssigner;
    specializeAddressSpace(module, &wgslAddressSpaceAssigner);
}

static bool _isRawPointerType(IRType* type)
{
    if (!type)
        return false;
    if (isUserPointerType(type))
        return true;
    if (type->getOp() == kIROp_RawPointerType)
        return true;
    if (auto ptrType = as<IRPtrTypeBase>(type))
    {
        if (ptrType->getAddressSpace() == AddressSpace::UserPointer)
            return true;
    }
    return false;
}

static bool _isRawPointer(IRInst* inst)
{
    return inst && _isRawPointerType(inst->getDataType());
}

static bool _isAtomicInstOp(IROp op)
{
    switch (op)
    {
    case kIROp_AtomicLoad:
    case kIROp_AtomicStore:
    case kIROp_AtomicExchange:
    case kIROp_AtomicCompareExchange:
    case kIROp_AtomicAdd:
    case kIROp_AtomicSub:
    case kIROp_AtomicAnd:
    case kIROp_AtomicOr:
    case kIROp_AtomicXor:
    case kIROp_AtomicMin:
    case kIROp_AtomicMax:
    case kIROp_AtomicInc:
    case kIROp_AtomicDec:
        return true;
    default:
        return false;
    }
}

static bool _isRawPointerArithmeticOp(IROp op)
{
    switch (op)
    {
    case kIROp_GetOffsetPtr:
    case kIROp_GetElementPtr:
    case kIROp_FieldAddress:
    case kIROp_Add:
    case kIROp_Sub:
        return true;
    default:
        return false;
    }
}

static bool _isImmutableGlobalVar(IRGlobalVar* gv)
{
    if (!gv)
        return false;
    for (auto use = gv->firstUse; use; use = use->nextUse)
    {
        auto user = use->getUser();
        if (as<IRDecoration>(user))
            continue;
        auto load = as<IRLoad>(user);
        if (!load || load->getPtr() != gv)
            return false;
    }
    return true;
}

static bool _isZeroArgRootPtrInst(IRInst* inst)
{
    IRInst* cur = inst;
    for (int depth = 0; depth < 8 && cur != nullptr; ++depth)
    {
        if (auto call = as<IRCall>(cur))
            return call->getArgCount() == 0;
        if (cur->getOp() == kIROp_CastIntToPtr || cur->getOp() == kIROp_PtrCast ||
            cur->getOp() == kIROp_BitCast)
        {
            cur = cur->getOperand(0);
            continue;
        }
        break;
    }
    return false;
}

static bool _isPureRootInitFunc(IRFunc* func, int depth = 0)
{
    if (!func || depth > 4)
        return false;
    auto block = func->getFirstBlock();
    if (!block || block->getNextBlock())
        return false;
    for (auto child : block->getChildren())
    {
        switch (child->getOp())
        {
        case kIROp_RequirePrelude:
        case kIROp_RequireTargetExtension:
        case kIROp_CastIntToPtr:
        case kIROp_CastPtrToInt:
        case kIROp_PtrCast:
        case kIROp_BitCast:
        case kIROp_IntCast:
        case kIROp_MakeVector:
        case kIROp_Swizzle:
        case kIROp_GetElement:
        case kIROp_Return:
            break;
        case kIROp_GenericAsm:
            // Operand 0 is the asm template string; require zero extra value operands.
            if (child->getOperandCount() != 1)
                return false;
            break;
        case kIROp_Call:
            {
                auto call = cast<IRCall>(child);
                if (call->getArgCount() != 0)
                    return false;
                auto callee = as<IRFunc>(call->getCallee());
                if (!_isPureRootInitFunc(callee, depth + 1))
                    return false;
            }
            break;
        default:
            return false;
        }
    }
    return true;
}

struct PureRootInitRecipe
{
    enum class Kind
    {
        None,
        ModuleConstant,
        ZeroArgCall,
        CastZeroArgCall,
    };
    Kind kind = Kind::None;
    IRInst* constantVal = nullptr;
    IRFunc* callee = nullptr;
    IRType* resultType = nullptr;

    bool operator==(const PureRootInitRecipe& other) const
    {
        return kind == other.kind && constantVal == other.constantVal && callee == other.callee &&
               resultType == other.resultType;
    }
};

static PureRootInitRecipe _analyzePureRootInitValue(IRModule* module, IRInst* val)
{
    PureRootInitRecipe recipe;
    if (!val)
        return recipe;
    if (val->getParent() == module->getModuleInst())
    {
        recipe.kind = PureRootInitRecipe::Kind::ModuleConstant;
        recipe.constantVal = val;
        recipe.resultType = val->getDataType();
        return recipe;
    }
    if (auto call = as<IRCall>(val))
    {
        if (call->getArgCount() == 0)
        {
            if (auto callee = as<IRFunc>(call->getCallee()))
            {
                if (_isPureRootInitFunc(callee))
                {
                    recipe.kind = PureRootInitRecipe::Kind::ZeroArgCall;
                    recipe.callee = callee;
                    recipe.resultType = val->getDataType();
                    return recipe;
                }
            }
        }
        return recipe;
    }
    IRInst* cur = val;
    bool unwrappedCast = false;
    for (int depth = 0; depth < 8 && cur != nullptr; ++depth)
    {
        if (cur->getOp() == kIROp_CastIntToPtr || cur->getOp() == kIROp_PtrCast ||
            cur->getOp() == kIROp_BitCast)
        {
            cur = cur->getOperand(0);
            unwrappedCast = true;
            continue;
        }
        break;
    }
    if (unwrappedCast)
    {
        if (auto call = as<IRCall>(cur))
        {
            if (call->getArgCount() == 0)
            {
                if (auto callee = as<IRFunc>(call->getCallee()))
                {
                    if (_isPureRootInitFunc(callee))
                    {
                        recipe.kind = PureRootInitRecipe::Kind::CastZeroArgCall;
                        recipe.callee = callee;
                        recipe.resultType = val->getDataType();
                        return recipe;
                    }
                }
            }
        }
    }
    return recipe;
}

static bool _hasNonDecorationUses(IRInst* inst)
{
    for (auto use = inst->firstUse; use; use = use->nextUse)
    {
        if (!as<IRDecoration>(use->getUser()))
            return true;
    }
    return false;
}

// `moveGlobalVarInitializationToEntryPoints` runs before `lowerRawPointersForWGSL` and turns
// `static Root* root = (Root*)__gpu_root_ptr();` into an entry-point `store(root, initVal)` plus
// `load(root)` in subsequent blocks/helpers. Reading `var<private> root` is treated as non-uniform
// by WGSL uniformity analysis (breaking `workgroupBarrier()`) and prevents hoisting/sharing the
// single `getResource<storage_buffer>` root handle across blocks. Promote write-once entry-init
// global raw pointers back to SSA values and eliminate the dead `var<private>` global.
static void _promoteEntryInitGlobalRawPointers(IRModule* module)
{
    List<IRGlobalVar*> candidateGlobals;
    for (auto inst : module->getGlobalInsts())
    {
        auto gv = as<IRGlobalVar>(inst);
        if (!gv || gv->getFirstBlock() != nullptr)
            continue;
        auto gvPtrType = as<IRPtrTypeBase>(gv->getDataType());
        if (!gvPtrType || !_isRawPointerType((IRType*)gvPtrType->getValueType()))
            continue;
        candidateGlobals.add(gv);
    }

    for (auto gv : candidateGlobals)
    {
        List<IRStore*> stores;
        List<IRLoad*> loads;
        bool valid = true;
        for (auto use = gv->firstUse; use; use = use->nextUse)
        {
            auto user = use->getUser();
            if (as<IRDecoration>(user))
                continue;
            if (auto store = as<IRStore>(user))
            {
                if (store->getPtr() != gv)
                {
                    valid = false;
                    break;
                }
                stores.add(store);
            }
            else if (auto load = as<IRLoad>(user))
            {
                if (load->getPtr() != gv)
                {
                    valid = false;
                    break;
                }
                loads.add(load);
            }
            else
            {
                valid = false;
                break;
            }
        }
        if (!valid || stores.getCount() == 0)
            continue;

        // Every store must be a single initialization in the first block of an entry point.
        Dictionary<IRFunc*, IRStore*> entryStoreMap;
        bool hasUnifiedRecipe = true;
        PureRootInitRecipe unifiedRecipe;
        for (auto store : stores)
        {
            auto blk = as<IRBlock>(store->getParent());
            auto ep = blk ? as<IRFunc>(blk->getParent()) : nullptr;
            if (!ep || !ep->findDecoration<IREntryPointDecoration>() || blk != ep->getFirstBlock() ||
                entryStoreMap.containsKey(ep))
            {
                valid = false;
                break;
            }
            entryStoreMap.add(ep, store);

            auto r = _analyzePureRootInitValue(module, store->getVal());
            if (r.kind == PureRootInitRecipe::Kind::None)
            {
                hasUnifiedRecipe = false;
            }
            else if (unifiedRecipe.kind == PureRootInitRecipe::Kind::None)
            {
                unifiedRecipe = r;
            }
            else if (!(unifiedRecipe == r))
            {
                hasUnifiedRecipe = false;
            }
        }
        if (!valid)
            continue;

        Dictionary<IRFunc*, IRInst*> helperInitCache;
        bool hasRemainingLoads = false;
        for (auto load : loads)
        {
            auto blk = as<IRBlock>(load->getParent());
            auto func = blk ? as<IRFunc>(blk->getParent()) : nullptr;
            if (!func)
            {
                hasRemainingLoads = true;
                continue;
            }

            IRStore* epStore = nullptr;
            if (entryStoreMap.tryGetValue(func, epStore) && epStore)
            {
                bool dominated = (blk != func->getFirstBlock());
                if (!dominated)
                {
                    for (auto cur = epStore->getNextInst(); cur; cur = cur->getNextInst())
                    {
                        if (cur == load)
                        {
                            dominated = true;
                            break;
                        }
                    }
                }
                if (dominated)
                {
                    load->replaceUsesWith(epStore->getVal());
                    load->removeAndDeallocate();
                    continue;
                }
                hasRemainingLoads = true;
                continue;
            }

            if (hasUnifiedRecipe && unifiedRecipe.kind != PureRootInitRecipe::Kind::None &&
                func->getFirstBlock() != nullptr && func != unifiedRecipe.callee)
            {
                IRInst* helperVal = nullptr;
                if (!helperInitCache.tryGetValue(func, helperVal))
                {
                    if (unifiedRecipe.kind == PureRootInitRecipe::Kind::ModuleConstant)
                    {
                        helperVal = unifiedRecipe.constantVal;
                    }
                    else
                    {
                        IRBuilder b(module);
                        b.setInsertBefore(func->getFirstBlock()->getFirstOrdinaryInst());
                        if (unifiedRecipe.kind == PureRootInitRecipe::Kind::ZeroArgCall)
                        {
                            helperVal = b.emitCallInst(
                                unifiedRecipe.resultType,
                                unifiedRecipe.callee,
                                0,
                                nullptr);
                        }
                        else
                        {
                            auto rawVal = b.emitCallInst(
                                unifiedRecipe.callee->getResultType(),
                                unifiedRecipe.callee,
                                0,
                                nullptr);
                            helperVal = b.emitCastIntToPtr(unifiedRecipe.resultType, rawVal);
                        }
                    }
                    helperInitCache.add(func, helperVal);
                }
                load->replaceUsesWith(helperVal);
                load->removeAndDeallocate();
                continue;
            }

            hasRemainingLoads = true;
        }

        if (!hasRemainingLoads)
        {
            for (auto store : stores)
            {
                IRInst* initVal = store->getVal();
                store->removeAndDeallocate();
                if (initVal && !_hasNonDecorationUses(initVal) &&
                    as<IRBlock>(initVal->getParent()) != nullptr &&
                    _analyzePureRootInitValue(module, initVal).kind !=
                        PureRootInitRecipe::Kind::None)
                {
                    IRInst* inner = nullptr;
                    if (initVal->getOp() == kIROp_CastIntToPtr ||
                        initVal->getOp() == kIROp_PtrCast || initVal->getOp() == kIROp_BitCast)
                    {
                        inner = initVal->getOperand(0);
                    }
                    initVal->removeAndDeallocate();
                    if (inner && as<IRCall>(inner) && !_hasNonDecorationUses(inner) &&
                        as<IRBlock>(inner->getParent()) != nullptr)
                    {
                        inner->removeAndDeallocate();
                    }
                }
            }
            if (!_hasNonDecorationUses(gv))
            {
                gv->removeAndDeallocate();
            }
        }
    }
}

static IRFunc* _findOrCreateWGSLResourceTableIntrinsic(
    IRModule* module,
    UnownedStringSlice nameHint,
    UnownedStringSlice wgslTemplate,
    IRType* resultType,
    UInt paramCount,
    IRType* const* paramTypes,
    bool readNone)
{
    for (auto inst : module->getGlobalInsts())
    {
        if (auto func = as<IRFunc>(inst))
        {
            if (auto hint = func->findDecoration<IRNameHintDecoration>())
            {
                if (hint->getName() == nameHint)
                    return func;
            }
        }
    }

    IRBuilder builder(module);
    builder.setInsertBefore(module->getModuleInst()->getFirstChild());
    auto func = builder.createFunc();
    auto funcType = builder.getFuncType(paramCount, paramTypes, resultType);
    func->setFullType(funcType);
    builder.addNameHintDecoration(func, nameHint);
    builder.addTargetIntrinsicDecoration(func, CapabilitySet(CapabilityName::wgsl), wgslTemplate);
    builder.addDecoration(
        func,
        kIROp_RequireWGSLExtensionDecoration,
        builder.getStringValue(toSlice("chromium_experimental_resource_table")));
    if (readNone)
    {
        builder.addDecoration(func, kIROp_ReadNoneDecoration);
    }
    return func;
}

static IRFunc* _findOrCreateGetStorageBufferFunc(IRModule* module, bool isRW)
{
    IRBuilder builder(module);
    IRType* uintType = builder.getUIntType();
    IRType* bufType = (IRType*)builder.getType(
        isRW ? kIROp_HLSLRWByteAddressBufferType : kIROp_HLSLByteAddressBufferType);
    IRType* params[] = {uintType};
    return _findOrCreateWGSLResourceTableIntrinsic(
        module,
        isRW ? toSlice("__wgsl_get_storage_buffer_rw") : toSlice("__wgsl_get_storage_buffer_read"),
        isRW ? toSlice("getResource<storage_buffer<read_write>>($0)")
             : toSlice("getResource<storage_buffer<read>>($0)"),
        bufType,
        1,
        params,
        /*readNone=*/true);
}

static IRFunc* _findOrCreateBufferLoad2Func(IRModule* module)
{
    IRBuilder builder(module);
    IRType* readBufType = (IRType*)builder.getType(kIROp_HLSLByteAddressBufferType);
    IRType* uintType = builder.getUIntType();
    IRType* vec2U32Type = builder.getVectorType(uintType, 2);
    IRType* params[] = {readBufType, uintType};
    return _findOrCreateWGSLResourceTableIntrinsic(
        module,
        toSlice("__wgsl_buffer_load2_read"),
        toSlice("bufferLoad2($0, $1)"),
        vec2U32Type,
        2,
        params,
        /*readNone=*/true);
}

static IRFunc* _findOrCreateBufferAtomicFunc(IRModule* module, IROp atomicOp)
{
    IRBuilder builder(module);
    IRType* rwBufType = (IRType*)builder.getType(kIROp_HLSLRWByteAddressBufferType);
    IRType* uintType = builder.getUIntType();
    IRType* voidType = builder.getVoidType();

    switch (atomicOp)
    {
    case kIROp_AtomicLoad:
        {
            IRType* params[] = {rwBufType, uintType};
            return _findOrCreateWGSLResourceTableIntrinsic(
                module,
                toSlice("__wgsl_buffer_atomic_load"),
                toSlice("bufferAtomicLoad($0, $1)"),
                uintType,
                2,
                params,
                false);
        }
    case kIROp_AtomicStore:
        {
            IRType* params[] = {rwBufType, uintType, uintType};
            return _findOrCreateWGSLResourceTableIntrinsic(
                module,
                toSlice("__wgsl_buffer_atomic_store"),
                toSlice("bufferAtomicStore($0, $1, $2)"),
                voidType,
                3,
                params,
                false);
        }
    case kIROp_AtomicCompareExchange:
        {
            IRType* params[] = {rwBufType, uintType, uintType, uintType};
            return _findOrCreateWGSLResourceTableIntrinsic(
                module,
                toSlice("__wgsl_buffer_atomic_cas"),
                toSlice("bufferAtomicCompareExchange($0, $1, $2, $3)"),
                uintType,
                4,
                params,
                false);
        }
    case kIROp_AtomicAdd:
    case kIROp_AtomicInc:
        {
            IRType* params[] = {rwBufType, uintType, uintType};
            return _findOrCreateWGSLResourceTableIntrinsic(
                module,
                toSlice("__wgsl_buffer_atomic_add"),
                toSlice("bufferAtomicAdd($0, $1, $2)"),
                uintType,
                3,
                params,
                false);
        }
    case kIROp_AtomicSub:
    case kIROp_AtomicDec:
        {
            IRType* params[] = {rwBufType, uintType, uintType};
            return _findOrCreateWGSLResourceTableIntrinsic(
                module,
                toSlice("__wgsl_buffer_atomic_sub"),
                toSlice("bufferAtomicSub($0, $1, $2)"),
                uintType,
                3,
                params,
                false);
        }
    case kIROp_AtomicMax:
        {
            IRType* params[] = {rwBufType, uintType, uintType};
            return _findOrCreateWGSLResourceTableIntrinsic(
                module,
                toSlice("__wgsl_buffer_atomic_max"),
                toSlice("bufferAtomicMax($0, $1, $2)"),
                uintType,
                3,
                params,
                false);
        }
    case kIROp_AtomicMin:
        {
            IRType* params[] = {rwBufType, uintType, uintType};
            return _findOrCreateWGSLResourceTableIntrinsic(
                module,
                toSlice("__wgsl_buffer_atomic_min"),
                toSlice("bufferAtomicMin($0, $1, $2)"),
                uintType,
                3,
                params,
                false);
        }
    case kIROp_AtomicAnd:
        {
            IRType* params[] = {rwBufType, uintType, uintType};
            return _findOrCreateWGSLResourceTableIntrinsic(
                module,
                toSlice("__wgsl_buffer_atomic_and"),
                toSlice("bufferAtomicAnd($0, $1, $2)"),
                uintType,
                3,
                params,
                false);
        }
    case kIROp_AtomicOr:
        {
            IRType* params[] = {rwBufType, uintType, uintType};
            return _findOrCreateWGSLResourceTableIntrinsic(
                module,
                toSlice("__wgsl_buffer_atomic_or"),
                toSlice("bufferAtomicOr($0, $1, $2)"),
                uintType,
                3,
                params,
                false);
        }
    case kIROp_AtomicXor:
        {
            IRType* params[] = {rwBufType, uintType, uintType};
            return _findOrCreateWGSLResourceTableIntrinsic(
                module,
                toSlice("__wgsl_buffer_atomic_xor"),
                toSlice("bufferAtomicXor($0, $1, $2)"),
                uintType,
                3,
                params,
                false);
        }
    case kIROp_AtomicExchange:
        {
            IRType* params[] = {rwBufType, uintType, uintType};
            return _findOrCreateWGSLResourceTableIntrinsic(
                module,
                toSlice("__wgsl_buffer_atomic_exchange"),
                toSlice("bufferAtomicExchange($0, $1, $2)"),
                uintType,
                3,
                params,
                false);
        }
    default:
        SLANG_UNEXPECTED("Unhandled atomic opcode in WGSL ResourceTable BDA lowering");
    }
}

struct WGSLPointerSlotOffset
{
    IRInst* slot = nullptr;
    IRInst* offset = nullptr;
    IRInst* baseAddr = nullptr;
};

struct WGSLHandleCacheKey
{
    IRFunc* func = nullptr;
    IRInst* slot = nullptr;
    bool isRW = false;

    bool operator==(const WGSLHandleCacheKey& other) const
    {
        return func == other.func && slot == other.slot && isRW == other.isRW;
    }

    HashCode getHashCode() const
    {
        return combineHash(
            combineHash(Slang::getHashCode(func), Slang::getHashCode(slot)),
            Slang::getHashCode(isRW));
    }
};

struct WGSLGlobalLoadCacheKey
{
    IRFunc* func = nullptr;
    IRGlobalVar* globalVar = nullptr;

    bool operator==(const WGSLGlobalLoadCacheKey& other) const
    {
        return func == other.func && globalVar == other.globalVar;
    }

    HashCode getHashCode() const
    {
        return combineHash(Slang::getHashCode(func), Slang::getHashCode(globalVar));
    }
};

struct WGSLRootFieldLoadKey
{
    IRFunc* func = nullptr;
    IRInst* basePtr = nullptr;
    IRIntegerValue byteOffset = 0;
    IRType* loadType = nullptr;

    bool operator==(const WGSLRootFieldLoadKey& other) const
    {
        return func == other.func && basePtr == other.basePtr && byteOffset == other.byteOffset &&
               loadType == other.loadType;
    }

    HashCode getHashCode() const
    {
        HashCode h = combineHash(Slang::getHashCode(func), Slang::getHashCode(basePtr));
        h = combineHash(h, Slang::getHashCode(byteOffset));
        return combineHash(h, Slang::getHashCode(loadType));
    }
};

struct WGSLResourceTableBdaContext
{
    IRModule* module = nullptr;
    TargetProgram* targetProgram = nullptr;
    bool is64Bit = true;
    Dictionary<IRInst*, WGSLPointerSlotOffset> slotOffsetCache;
    Dictionary<WGSLHandleCacheKey, IRInst*> handleCache;
    Dictionary<WGSLGlobalLoadCacheKey, IRInst*> hoistedGlobalLoadCache;
    Dictionary<IRFunc*, IRInst*> lastHoistedHandlePerFunc;
    Dictionary<WGSLRootFieldLoadKey, IRInst*> cseLoadCache;

    void setInsertAfterEntryHandles(IRBuilder& builder, IRFunc* func, IRBlock* block)
    {
        if (func && block == func->getFirstBlock())
        {
            IRInst* lastHandle = nullptr;
            if (lastHoistedHandlePerFunc.tryGetValue(func, lastHandle) && lastHandle)
            {
                builder.setInsertAfter(lastHandle);
                return;
            }
        }
        builder.setInsertBefore(block->getFirstOrdinaryInst());
    }

    IRInst* getOrHoistImmutableGlobalLoad(IRFunc* func, IRGlobalVar* gv)
    {
        WGSLGlobalLoadCacheKey key{func, gv};
        IRInst* cached = nullptr;
        if (hoistedGlobalLoadCache.tryGetValue(key, cached))
            return cached;

        auto firstBlock = func->getFirstBlock();
        SLANG_ASSERT(firstBlock);
        IRBuilder entryBuilder(module);
        setInsertAfterEntryHandles(entryBuilder, func, firstBlock);
        auto hoisted = entryBuilder.emitLoad(gv);
        hoistedGlobalLoadCache.add(key, hoisted);
        return hoisted;
    }

    static constexpr uint32_t kWasm32PageShift = 20u;
    static constexpr uint32_t kWasm32PageTableSlot = 65280u;
    static constexpr uint32_t kWasm32PteByteShift = 3u;

    WGSLPointerSlotOffset splitWasm32PointerU32(
        IRBuilder& builder,
        IRFunc* currentFunc,
        IRInst* rawU32)
    {
        auto u32Type = builder.getUIntType();
        auto vec2U32Type = builder.getVectorType(u32Type, 2);
        auto ptHandle = getOrCreateStorageBufferHandle(
            currentFunc,
            builder.getIntValue(u32Type, kWasm32PageTableSlot),
            /*isRW=*/false);
        auto page =
            builder.emitShr(u32Type, rawU32, builder.getIntValue(u32Type, kWasm32PageShift));
        auto pteByteOffset =
            builder.emitShl(u32Type, page, builder.getIntValue(u32Type, kWasm32PteByteShift));
        auto load2Func = _findOrCreateBufferLoad2Func(module);
        IRInst* loadArgs[] = {ptHandle, pteByteOffset};
        auto pte = builder.emitCallInst(vec2U32Type, load2Func, 2, loadArgs);
        // Emit baseAddr/offset before slot so slot (and any handle inserted after slot) always
        // follows offset in the same block.
        auto baseAddr = builder.emitElementExtract(pte, IRIntegerValue(1));
        auto offset = builder.emitSub(u32Type, rawU32, baseAddr);
        auto slot = builder.emitElementExtract(pte, IRIntegerValue(0));
        return {slot, offset, baseAddr};
    }

    IRInst* emitScaledOffsetDelta(
        IRBuilder& builder,
        IRInst* baseOffset,
        IRInst* index,
        IRIntegerValue stride,
        bool isSub)
    {
        auto u32Type = builder.getUIntType();
        if (auto idxLit = as<IRIntLit>(index))
        {
            IRIntegerValue totalDelta = idxLit->getValue() * stride;
            if (totalDelta == 0)
                return baseOffset;
            auto deltaVal = builder.getIntValue(u32Type, (uint32_t)totalDelta);
            return isSub ? builder.emitSub(u32Type, baseOffset, deltaVal)
                         : builder.emitAdd(u32Type, baseOffset, deltaVal);
        }

        IRInst* indexU32 = (index->getDataType() == u32Type)
                               ? index
                               : builder.emitCast(u32Type, index);
        IRInst* delta = (stride == 1)
                            ? indexU32
                            : builder.emitMul(
                                  u32Type,
                                  indexU32,
                                  builder.getIntValue(u32Type, (uint32_t)stride));
        return isSub ? builder.emitSub(u32Type, baseOffset, delta)
                     : builder.emitAdd(u32Type, baseOffset, delta);
    }

    WGSLPointerSlotOffset getPointerSlotAndOffset(IRBuilder& builder, IRFunc* currentFunc, IRInst* ptr)
    {
        const bool inBlock = as<IRBlock>(ptr->getParent()) != nullptr;
        WGSLPointerSlotOffset cached;
        if (inBlock && slotOffsetCache.tryGetValue(ptr, cached))
            return cached;

        // Hoist repeated loads of an immutable global pointer variable (e.g. `static Root* root`)
        // to the function entry block so `slot` and `getResource` are shared across loops/blocks.
        if (auto load = as<IRLoad>(ptr))
        {
            if (auto gv = as<IRGlobalVar>(load->getPtr()))
            {
                if (_isImmutableGlobalVar(gv) && currentFunc && currentFunc->getFirstBlock())
                {
                    auto hoistedLoad = getOrHoistImmutableGlobalLoad(currentFunc, gv);
                    if (hoistedLoad != ptr)
                    {
                        auto so = getPointerSlotAndOffset(builder, currentFunc, hoistedLoad);
                        if (inBlock)
                            slotOffsetCache.add(ptr, so);
                        return so;
                    }
                }
            }
        }

        auto savedLoc = builder.getInsertLoc();
        if (inBlock)
        {
            if (as<IRParam, IRDynamicCastBehavior::NoUnwrap>(ptr))
            {
                setInsertAfterEntryHandles(builder, currentFunc, as<IRBlock>(ptr->getParent()));
            }
            else
            {
                setInsertAfterOrdinaryInst(&builder, ptr);
            }
        }

        auto u32Type = builder.getUIntType();
        auto vec2U32Type = builder.getVectorType(u32Type, 2);
        WGSLPointerSlotOffset result;

        switch (ptr->getOp())
        {
        case kIROp_PtrLit:
            {
                auto ptrLit = as<IRPtrLit>(ptr);
                uint64_t val =
                    (ptrLit && ptrLit->getValue()) ? (uint64_t)(uintptr_t)ptrLit->getValue() : 0ULL;
                if (is64Bit)
                {
                    result.offset = builder.getIntValue(u32Type, (uint32_t)(val & 0xFFFFFFFFu));
                    result.slot = builder.getIntValue(u32Type, (uint32_t)(val >> 32));
                }
                else
                {
                    uint32_t v32 = (uint32_t)val;
                    if (v32 == 0u)
                    {
                        result.slot = builder.getIntValue(u32Type, 0u);
                        result.offset = builder.getIntValue(u32Type, 0u);
                        result.baseAddr = builder.getIntValue(u32Type, 0u);
                    }
                    else
                    {
                        result = splitWasm32PointerU32(
                            builder,
                            currentFunc,
                            builder.getIntValue(u32Type, v32));
                    }
                }
            }
            break;

        case kIROp_CastIntToPtr:
            {
                auto op0 = ptr->getOperand(0);
                if (is64Bit)
                {
                    if (as<IRVectorType>(op0->getDataType()))
                    {
                        result.offset = builder.emitElementExtract(op0, IRIntegerValue(0));
                        result.slot = builder.emitElementExtract(op0, IRIntegerValue(1));
                    }
                    else if (auto intLit = as<IRIntLit>(op0))
                    {
                        uint64_t val = (uint64_t)intLit->getValue();
                        result.offset = builder.getIntValue(u32Type, (uint32_t)(val & 0xFFFFFFFFu));
                        result.slot = builder.getIntValue(u32Type, (uint32_t)(val >> 32));
                    }
                    else
                    {
                        auto inner = op0;
                        while (auto intCast = as<IRIntCast>(inner))
                            inner = intCast->getOperand(0);
                        if (as<IRVectorType>(inner->getDataType()))
                        {
                            result.offset = builder.emitElementExtract(inner, IRIntegerValue(0));
                            result.slot = builder.emitElementExtract(inner, IRIntegerValue(1));
                        }
                        else if (
                            inner->getOp() == kIROp_CastPtrToInt &&
                            _isRawPointer(inner->getOperand(0)))
                        {
                            result =
                                getPointerSlotAndOffset(builder, currentFunc, inner->getOperand(0));
                        }
                        else
                        {
                            auto vec2Val =
                                builder.emitIntrinsicInst(vec2U32Type, kIROp_CastPtrToInt, 1, &ptr);
                            result.offset = builder.emitElementExtract(vec2Val, IRIntegerValue(0));
                            result.slot = builder.emitElementExtract(vec2Val, IRIntegerValue(1));
                        }
                    }
                }
                else
                {
                    auto inner = op0;
                    while (auto intCast = as<IRIntCast>(inner))
                        inner = intCast->getOperand(0);
                    if (inner->getOp() == kIROp_CastPtrToInt && _isRawPointer(inner->getOperand(0)))
                    {
                        result =
                            getPointerSlotAndOffset(builder, currentFunc, inner->getOperand(0));
                    }
                    else if (auto intLit = as<IRIntLit>(inner))
                    {
                        uint32_t v32 = (uint32_t)intLit->getValue();
                        if (v32 == 0u)
                        {
                            result.slot = builder.getIntValue(u32Type, 0u);
                            result.offset = builder.getIntValue(u32Type, 0u);
                            result.baseAddr = builder.getIntValue(u32Type, 0u);
                        }
                        else
                        {
                            result = splitWasm32PointerU32(
                                builder,
                                currentFunc,
                                builder.getIntValue(u32Type, v32));
                        }
                    }
                    else
                    {
                        auto rawU32 = (inner->getDataType() == u32Type)
                                          ? inner
                                          : builder.emitCast(u32Type, inner);
                        result = splitWasm32PointerU32(builder, currentFunc, rawU32);
                    }
                }
            }
            break;

        case kIROp_PtrCast:
        case kIROp_BitCast:
            {
                auto op0 = ptr->getOperand(0);
                if (_isRawPointer(op0))
                {
                    result = getPointerSlotAndOffset(builder, currentFunc, op0);
                }
                else if (is64Bit && as<IRVectorType>(op0->getDataType()))
                {
                    result.offset = builder.emitElementExtract(op0, IRIntegerValue(0));
                    result.slot = builder.emitElementExtract(op0, IRIntegerValue(1));
                }
                else if (is64Bit)
                {
                    auto vec2Val =
                        builder.emitIntrinsicInst(vec2U32Type, kIROp_CastPtrToInt, 1, &ptr);
                    result.offset = builder.emitElementExtract(vec2Val, IRIntegerValue(0));
                    result.slot = builder.emitElementExtract(vec2Val, IRIntegerValue(1));
                }
                else
                {
                    auto rawU32 = builder.emitIntrinsicInst(u32Type, kIROp_CastPtrToInt, 1, &ptr);
                    result = splitWasm32PointerU32(builder, currentFunc, rawU32);
                }
            }
            break;

        case kIROp_GetOffsetPtr:
        case kIROp_GetElementPtr:
            {
                auto basePtr = ptr->getOperand(0);
                auto index = ptr->getOperand(1);
                auto base = getPointerSlotAndOffset(builder, currentFunc, basePtr);
                auto ptrType = as<IRPtrTypeBase>(ptr->getDataType());
                SLANG_ASSERT(ptrType);
                auto elemType = (IRType*)ptrType->getValueType();
                IRSizeAndAlignment sizeAlignment;
                getNaturalSizeAndAlignment(targetProgram->getTargetReq(), elemType, &sizeAlignment);
                result.slot = base.slot;
                result.baseAddr = base.baseAddr;
                result.offset = emitScaledOffsetDelta(
                    builder,
                    base.offset,
                    index,
                    sizeAlignment.getStride(),
                    /*isSub=*/false);
            }
            break;

        case kIROp_FieldAddress:
            {
                auto basePtr = ptr->getOperand(0);
                auto fieldKey = ptr->getOperand(1);
                auto base = getPointerSlotAndOffset(builder, currentFunc, basePtr);
                auto ptrType = as<IRPtrTypeBase>(basePtr->getDataType());
                SLANG_ASSERT(ptrType);
                auto structType = as<IRStructType>(ptrType->getValueType());
                SLANG_ASSERT(structType);
                IRStructField* targetField = nullptr;
                for (auto field : structType->getFields())
                {
                    if (field->getKey() == fieldKey)
                    {
                        targetField = field;
                        break;
                    }
                }
                IRIntegerValue fieldOffset = 0;
                if (targetField)
                {
                    getNaturalOffset(targetProgram->getTargetReq(), targetField, &fieldOffset);
                }
                result.slot = base.slot;
                result.baseAddr = base.baseAddr;
                if (fieldOffset == 0)
                {
                    result.offset = base.offset;
                }
                else
                {
                    auto offsetVal = builder.getIntValue(u32Type, (uint32_t)fieldOffset);
                    result.offset = builder.emitAdd(u32Type, base.offset, offsetVal);
                }
            }
            break;

        case kIROp_Add:
            {
                IRInst* ptrOp =
                    _isRawPointer(ptr->getOperand(0)) ? ptr->getOperand(0) : ptr->getOperand(1);
                IRInst* idxOp = (ptrOp == ptr->getOperand(0)) ? ptr->getOperand(1) : ptr->getOperand(0);
                auto base = getPointerSlotAndOffset(builder, currentFunc, ptrOp);
                auto ptrType = as<IRPtrTypeBase>(ptrOp->getDataType());
                auto elemType = (IRType*)ptrType->getValueType();
                IRSizeAndAlignment sizeAlignment;
                getNaturalSizeAndAlignment(targetProgram->getTargetReq(), elemType, &sizeAlignment);
                result.slot = base.slot;
                result.baseAddr = base.baseAddr;
                result.offset = emitScaledOffsetDelta(
                    builder,
                    base.offset,
                    idxOp,
                    sizeAlignment.getStride(),
                    /*isSub=*/false);
            }
            break;

        case kIROp_Sub:
            {
                auto ptrOp = ptr->getOperand(0);
                auto idxOp = ptr->getOperand(1);
                auto base = getPointerSlotAndOffset(builder, currentFunc, ptrOp);
                auto ptrType = as<IRPtrTypeBase>(ptrOp->getDataType());
                auto elemType = (IRType*)ptrType->getValueType();
                IRSizeAndAlignment sizeAlignment;
                getNaturalSizeAndAlignment(targetProgram->getTargetReq(), elemType, &sizeAlignment);
                result.slot = base.slot;
                result.baseAddr = base.baseAddr;
                result.offset = emitScaledOffsetDelta(
                    builder,
                    base.offset,
                    idxOp,
                    sizeAlignment.getStride(),
                    /*isSub=*/true);
            }
            break;

        default:
            {
                if (is64Bit)
                {
                    auto vec2Val =
                        builder.emitIntrinsicInst(vec2U32Type, kIROp_CastPtrToInt, 1, &ptr);
                    result.offset = builder.emitElementExtract(vec2Val, IRIntegerValue(0));
                    result.slot = builder.emitElementExtract(vec2Val, IRIntegerValue(1));
                }
                else
                {
                    auto rawU32 = builder.emitIntrinsicInst(u32Type, kIROp_CastPtrToInt, 1, &ptr);
                    result = splitWasm32PointerU32(builder, currentFunc, rawU32);
                }
            }
            break;
        }

        builder.setInsertLoc(savedLoc);
        if (inBlock)
        {
            slotOffsetCache.add(ptr, result);
        }
        return result;
    }

    IRInst* getOrCreateStorageBufferHandle(IRFunc* currentFunc, IRInst* slotU32, bool isRW)
    {
        WGSLHandleCacheKey key{currentFunc, slotU32, isRW};
        IRInst* cached = nullptr;
        const bool isBlockLocalSlot = as<IRBlock>(slotU32->getParent()) != nullptr;
        if (handleCache.tryGetValue(key, cached))
            return cached;

        auto getBufFunc = _findOrCreateGetStorageBufferFunc(module, isRW);
        IRBuilder handleBuilder(module);
        if (isBlockLocalSlot)
        {
            setInsertAfterOrdinaryInst(&handleBuilder, slotU32);
        }
        else
        {
            SLANG_ASSERT(currentFunc && currentFunc->getFirstBlock());
            auto firstBlock = currentFunc->getFirstBlock();
            IRInst* lastHandle = nullptr;
            if (lastHoistedHandlePerFunc.tryGetValue(currentFunc, lastHandle) && lastHandle)
            {
                handleBuilder.setInsertAfter(lastHandle);
            }
            else
            {
                handleBuilder.setInsertBefore(firstBlock->getFirstOrdinaryInst());
            }
        }

        auto bufType = getBufFunc->getResultType();
        IRInst* args[] = {slotU32};
        auto handle = handleBuilder.emitCallInst(bufType, getBufFunc, 1, args);
        handleCache.add(key, handle);
        if (!isBlockLocalSlot && currentFunc)
        {
            lastHoistedHandlePerFunc.set(currentFunc, handle);
        }
        return handle;
    }

    IRInst* packPointerFromSlotAndOffset(
        IRBuilder& builder,
        IRType* ptrType,
        WGSLPointerSlotOffset so)
    {
        auto u32Type = builder.getUIntType();
        if (is64Bit)
        {
            auto vec2U32Type = builder.getVectorType(u32Type, 2);
            IRInst* elems[] = {so.offset, so.slot};
            auto vec2Val = builder.emitMakeVector(vec2U32Type, 2, elems);
            return builder.emitCastIntToPtr(ptrType, vec2Val);
        }
        else
        {
            IRInst* packed = so.offset;
            if (so.baseAddr)
            {
                auto baseLit = as<IRIntLit>(so.baseAddr);
                if (!baseLit || baseLit->getValue() != 0)
                {
                    packed = builder.emitAdd(u32Type, so.baseAddr, so.offset);
                }
            }
            return builder.emitCastIntToPtr(ptrType, packed);
        }
    }
};

static bool _lowerRawPointersForWGSLResourceTable(
    IRModule* module,
    TargetProgram* targetProgram,
    const HashSet<IRFunc*>& reachableFuncs)
{
    const bool is64Bit = getPointerSize(targetProgram->getTargetReq()) == sizeof(uint64_t);

    // Normalize any bit_cast<Ptr>(vec2<u32>) or bit_cast<vec2<u32>>(Ptr) in global initializers
    // and reachable functions so downstream lowerBitCast never introduces u64 ops.
    if (is64Bit)
    {
        auto normalizeBitCastsInCode = [](IRGlobalValueWithCode* code)
        {
            for (auto block : code->getBlocks())
            {
                for (auto child : block->getModifiableChildren())
                {
                    if (child->getOp() != kIROp_BitCast)
                        continue;
                    auto dstType = child->getDataType();
                    auto src = child->getOperand(0);
                    auto srcType = src->getDataType();
                    if (_isRawPointerType(dstType) && as<IRVectorType>(srcType))
                    {
                        IRBuilder b(child);
                        b.setInsertBefore(child);
                        auto replacement = b.emitCastIntToPtr(dstType, src);
                        child->replaceUsesWith(replacement);
                        child->removeAndDeallocate();
                    }
                    else if (as<IRVectorType>(dstType) && _isRawPointerType(srcType))
                    {
                        IRBuilder b(child);
                        b.setInsertBefore(child);
                        auto replacement = b.emitIntrinsicInst(dstType, kIROp_CastPtrToInt, 1, &src);
                        child->replaceUsesWith(replacement);
                        child->removeAndDeallocate();
                    }
                }
            }
        };
        for (auto inst : module->getGlobalInsts())
        {
            if (auto gv = as<IRGlobalVar>(inst))
                normalizeBitCastsInCode(gv);
        }
        for (auto func : reachableFuncs)
            normalizeBitCastsInCode(func);
    }

    _promoteEntryInitGlobalRawPointers(module);

    struct FuncInstPair
    {
        IRFunc* func;
        IRInst* inst;
    };
    List<FuncInstPair> rawLoads;
    List<FuncInstPair> rawStores;
    List<FuncInstPair> rawAtomics;
    List<FuncInstPair> rawPtrArith;

    for (auto func : reachableFuncs)
    {
        for (auto block : func->getBlocks())
        {
            for (auto child : block->getChildren())
            {
                if (auto load = as<IRLoad>(child))
                {
                    if (_isRawPointer(load->getPtr()))
                    {
                        rawLoads.add({func, load});
                    }
                }
                else if (auto store = as<IRStore>(child))
                {
                    if (_isRawPointer(store->getPtr()))
                    {
                        rawStores.add({func, store});
                    }
                }
                else if (_isAtomicInstOp(child->getOp()))
                {
                    if (child->getOperandCount() > 0 && _isRawPointer(child->getOperand(0)))
                    {
                        rawAtomics.add({func, child});
                    }
                }
                else if (_isRawPointerArithmeticOp(child->getOp()) && _isRawPointer(child))
                {
                    rawPtrArith.add({func, child});
                }
            }
        }
    }

    const bool hasRawPointerAccess =
        rawLoads.getCount() > 0 || rawStores.getCount() > 0 || rawAtomics.getCount() > 0;
    if (!hasRawPointerAccess && rawPtrArith.getCount() == 0)
        return false;

    WGSLResourceTableBdaContext ctx;
    ctx.module = module;
    ctx.targetProgram = targetProgram;
    ctx.is64Bit = is64Bit;

    auto decomposeConstOffsetPtr = [&](IRFunc* func, IRInst* ptr, IRIntegerValue& outConstOffset) -> IRInst*
    {
        IRIntegerValue totalOffset = 0;
        IRInst* cur = ptr;
        for (int depth = 0; depth < 32 && cur != nullptr; ++depth)
        {
            if (auto load = as<IRLoad>(cur))
            {
                if (auto gv = as<IRGlobalVar>(load->getPtr()))
                {
                    if (_isImmutableGlobalVar(gv) && func && func->getFirstBlock())
                    {
                        cur = ctx.getOrHoistImmutableGlobalLoad(func, gv);
                        break;
                    }
                }
                break;
            }
            if (cur->getOp() == kIROp_PtrCast || cur->getOp() == kIROp_BitCast)
            {
                auto inner = cur->getOperand(0);
                if (_isRawPointer(inner))
                {
                    cur = inner;
                    continue;
                }
                break;
            }
            if (cur->getOp() == kIROp_FieldAddress)
            {
                auto basePtr = cur->getOperand(0);
                auto fieldKey = cur->getOperand(1);
                auto ptrType = as<IRPtrTypeBase>(basePtr->getDataType());
                auto structType = ptrType ? as<IRStructType>(ptrType->getValueType()) : nullptr;
                if (!structType)
                    break;
                IRStructField* targetField = nullptr;
                for (auto field : structType->getFields())
                {
                    if (field->getKey() == fieldKey)
                    {
                        targetField = field;
                        break;
                    }
                }
                IRIntegerValue fieldOffset = 0;
                if (targetField)
                {
                    getNaturalOffset(targetProgram->getTargetReq(), targetField, &fieldOffset);
                }
                totalOffset += fieldOffset;
                cur = basePtr;
                continue;
            }
            if (cur->getOp() == kIROp_GetElementPtr || cur->getOp() == kIROp_GetOffsetPtr)
            {
                auto basePtr = cur->getOperand(0);
                auto idxLit = as<IRIntLit>(cur->getOperand(1));
                auto ptrType = as<IRPtrTypeBase>(cur->getDataType());
                if (!idxLit || !ptrType)
                    break;
                IRSizeAndAlignment sizeAlign;
                getNaturalSizeAndAlignment(
                    targetProgram->getTargetReq(),
                    (IRType*)ptrType->getValueType(),
                    &sizeAlign);
                totalOffset += idxLit->getValue() * sizeAlign.getStride();
                cur = basePtr;
                continue;
            }
            break;
        }
        outConstOffset = totalOffset;
        return cur;
    };

    // Peel all pointer projections (including dynamic GEP/GetOffsetPtr) to find the root base
    // pointer of any raw store/atomic so mutated arrays/buffers are never falsely treated as
    // read-only by CSE/hoisting.
    auto traceRootBasePtr = [](IRInst* ptr) -> IRInst*
    {
        IRInst* cur = ptr;
        while (cur)
        {
            if (cur->getOp() == kIROp_BitCast ||
                cur->getOp() == kIROp_FieldAddress ||
                cur->getOp() == kIROp_GetElementPtr ||
                cur->getOp() == kIROp_GetOffsetPtr)
            {
                cur = cur->getOperand(0);
                continue;
            }
            break;
        }
        return cur;
    };

    // Track functions with any raw writes/atomics and which base pointers are directly written.
    HashSet<IRFunc*> funcsWithRawWrites;
    HashSet<IRInst*> mutatedBasePtrs;
    for (auto& item : rawStores)
    {
        funcsWithRawWrites.add(item.func);
        IRInst* ptr = cast<IRStore>(item.inst)->getPtr();
        IRIntegerValue off = 0;
        IRInst* base = decomposeConstOffsetPtr(item.func, ptr, off);
        if (base)
            mutatedBasePtrs.add(base);
        if (IRInst* rootBase = traceRootBasePtr(ptr))
            mutatedBasePtrs.add(rootBase);
    }
    for (auto& item : rawAtomics)
    {
        funcsWithRawWrites.add(item.func);
        IRInst* ptr = item.inst->getOperand(0);
        IRIntegerValue off = 0;
        IRInst* base = decomposeConstOffsetPtr(item.func, ptr, off);
        if (base)
            mutatedBasePtrs.add(base);
        if (IRInst* rootBase = traceRootBasePtr(ptr))
            mutatedBasePtrs.add(rootBase);
    }

    auto isSafeToHoistRootOrReadOnly = [&](IRFunc* func, IRInst* basePtr) -> bool
    {
        if (!basePtr || !as<IRBlock>(basePtr->getParent()))
            return false;
        if (!funcsWithRawWrites.contains(func))
            return true;
        if (mutatedBasePtrs.contains(basePtr))
            return false;
        // Even in write-capable shaders, the immutable root struct pointer loaded in the entry
        // block (e.g. from nga_root_ptr immediate getter) is never mutated by the shader.
        if (basePtr->getParent() != func->getFirstBlock())
            return false;
        if (_isZeroArgRootPtrInst(basePtr))
        {
            return true;
        }
        if (auto load = as<IRLoad>(basePtr))
        {
            if (auto gv = as<IRGlobalVar>(load->getPtr()))
                return _isImmutableGlobalVar(gv);
        }
        return false;
    };

    auto isHoistableSmallType = [&](IRType* ty) -> bool
    {
        if (!ty)
            return false;
        if (_isRawPointerType(ty) || as<IRBasicType>(ty))
        {
            IRSizeAndAlignment sa;
            if (SLANG_SUCCEEDED(getNaturalSizeAndAlignment(targetProgram->getTargetReq(), ty, &sa)))
                return sa.size <= 8;
        }
        if (auto vt = as<IRVectorType>(ty))
        {
            IRSizeAndAlignment sa;
            if (SLANG_SUCCEEDED(getNaturalSizeAndAlignment(targetProgram->getTargetReq(), vt, &sa)))
                return sa.size <= 8;
        }
        return false;
    };

    // Count occurrences of hoistable loads so we only hoist multi-use scalars or raw pointers.
    Dictionary<WGSLRootFieldLoadKey, uint32_t> loadUseCounts;
    for (auto& item : rawLoads)
    {
        auto load = cast<IRLoad>(item.inst);
        IRType* loadTy = load->getDataType();
        if (!isHoistableSmallType(loadTy))
            continue;
        IRIntegerValue constOff = 0;
        IRInst* basePtr = decomposeConstOffsetPtr(item.func, load->getPtr(), constOff);
        if (!isSafeToHoistRootOrReadOnly(item.func, basePtr))
            continue;
        WGSLRootFieldLoadKey key{item.func, basePtr, constOff, loadTy};
        uint32_t c = 0;
        loadUseCounts.tryGetValue(key, c);
        loadUseCounts.set(key, c + 1u);
    }

    auto setInsertAfterLatestInBlock = [](IRBuilder& b, IRBlock* block, IRInst* const* insts, size_t n)
    {
        IRInst* latest = nullptr;
        for (auto child : block->getChildren())
        {
            for (size_t i = 0; i < n; ++i)
            {
                if (child == insts[i])
                {
                    latest = child;
                }
            }
        }
        if (latest && !as<IRParam, IRDynamicCastBehavior::NoUnwrap>(latest))
        {
            b.setInsertAfter(latest);
        }
        else
        {
            b.setInsertBefore(block->getFirstOrdinaryInst());
        }
    };

    // Same-block CSE cache for non-root pointers so we never speculatively hoist nullable
    // pointer dereferences across early-exit / null-check guards.
    struct BlockFieldLoadKey
    {
        IRBlock* block = nullptr;
        IRInst* basePtr = nullptr;
        IRIntegerValue byteOffset = 0;
        IRType* loadType = nullptr;
        bool operator==(const BlockFieldLoadKey& o) const
        {
            return block == o.block && basePtr == o.basePtr && byteOffset == o.byteOffset &&
                   loadType == o.loadType;
        }
        HashCode getHashCode() const
        {
            HashCode h = combineHash(Slang::getHashCode(block), Slang::getHashCode(basePtr));
            h = combineHash(h, Slang::getHashCode(byteOffset));
            return combineHash(h, Slang::getHashCode(loadType));
        }
    };
    Dictionary<BlockFieldLoadKey, IRInst*> sameBlockCseCache;

    for (auto& item : rawLoads)
    {
        auto load = cast<IRLoad>(item.inst);
        IRType* loadTy = load->getDataType();
        IRIntegerValue constOff = 0;
        IRInst* basePtr = decomposeConstOffsetPtr(item.func, load->getPtr(), constOff);
        const bool canCache = isHoistableSmallType(loadTy) &&
                              isSafeToHoistRootOrReadOnly(item.func, basePtr);
        if (canCache)
        {
            WGSLRootFieldLoadKey key{item.func, basePtr, constOff, loadTy};
            IRInst* cachedLoad = nullptr;
            if (ctx.cseLoadCache.tryGetValue(key, cachedLoad) && cachedLoad)
            {
                ctx.slotOffsetCache.remove(load);
                load->replaceUsesWith(cachedLoad);
                load->removeAndDeallocate();
                continue;
            }

            auto loadBlock = as<IRBlock>(load->getParent());
            BlockFieldLoadKey blkKey{loadBlock, basePtr, constOff, loadTy};
            if (loadBlock && sameBlockCseCache.tryGetValue(blkKey, cachedLoad) && cachedLoad)
            {
                ctx.slotOffsetCache.remove(load);
                load->replaceUsesWith(cachedLoad);
                load->removeAndDeallocate();
                continue;
            }

            uint32_t useCount = 0;
            loadUseCounts.tryGetValue(key, useCount);
            const bool isDirectRootPtr =
                basePtr->getParent() == item.func->getFirstBlock() &&
                !as<IRByteAddressBufferLoad>(basePtr) &&
                !mutatedBasePtrs.contains(basePtr) &&
                (_isZeroArgRootPtrInst(basePtr) ||
                 (as<IRLoad>(basePtr) && as<IRGlobalVar>(cast<IRLoad>(basePtr)->getPtr())));
            // Only hoist direct-root loads to the entry block when reused across multiple loads.
            // Hoisting single-use late/post-early-out root pointers (e.g. materials, clustered lights)
            // above early-outs pins dozens of storage_buffer handle/limit GPRs across the shader.
            const bool hoistToBaseBlock = isDirectRootPtr && (useCount >= 2u);
            if (hoistToBaseBlock)
            {
                auto baseBlock = cast<IRBlock>(basePtr->getParent());
                IRBuilder hoistBuilder(module);
                IRInst* anchor0[] = {basePtr};
                setInsertAfterLatestInBlock(hoistBuilder, baseBlock, anchor0, 1);
                auto baseSO = ctx.getPointerSlotAndOffset(hoistBuilder, item.func, basePtr);
                auto baseBufHandle =
                    ctx.getOrCreateStorageBufferHandle(item.func, baseSO.slot, /*isRW=*/false);
                IRInst* anchors[] = {basePtr, baseSO.offset, baseSO.slot, baseBufHandle};
                setInsertAfterLatestInBlock(hoistBuilder, baseBlock, anchors, 4);
                IRInst* finalOffset = baseSO.offset;
                if (constOff != 0)
                {
                    auto u32Type = hoistBuilder.getUIntType();
                    finalOffset = hoistBuilder.emitAdd(
                        u32Type,
                        baseSO.offset,
                        hoistBuilder.getIntValue(u32Type, (uint32_t)constOff));
                }
                auto alignment = hoistBuilder.getIntValue(hoistBuilder.getUIntType(), 0);
                IRInst* args[] = {baseBufHandle, finalOffset, alignment};
                auto bufLoad = hoistBuilder.emitIntrinsicInst(
                    loadTy,
                    kIROp_ByteAddressBufferLoad,
                    3,
                    args);
                ctx.cseLoadCache.set(key, bufLoad);
                ctx.slotOffsetCache.remove(load);
                load->replaceUsesWith(bufLoad);
                load->removeAndDeallocate();
                continue;
            }
        }

        IRBuilder builder(load);
        builder.setInsertBefore(load);
        auto so = ctx.getPointerSlotAndOffset(builder, item.func, load->getPtr());
        auto bufHandle = ctx.getOrCreateStorageBufferHandle(item.func, so.slot, /*isRW=*/false);
        auto alignment = builder.getIntValue(builder.getUIntType(), 0);
        IRInst* args[] = {bufHandle, so.offset, alignment};
        auto bufLoad = builder.emitIntrinsicInst(
            loadTy,
            kIROp_ByteAddressBufferLoad,
            3,
            args);
        if (canCache)
        {
            if (auto loadBlock = as<IRBlock>(load->getParent()))
            {
                sameBlockCseCache.set({loadBlock, basePtr, constOff, loadTy}, bufLoad);
            }
        }
        WGSLPointerSlotOffset existingSO;
        if (ctx.slotOffsetCache.tryGetValue(load, existingSO))
        {
            ctx.slotOffsetCache.add(bufLoad, existingSO);
        }
        load->replaceUsesWith(bufLoad);
        load->removeAndDeallocate();
    }

    for (auto& item : rawStores)
    {
        auto store = cast<IRStore>(item.inst);
        IRBuilder builder(store);
        builder.setInsertBefore(store);
        auto so = ctx.getPointerSlotAndOffset(builder, item.func, store->getPtr());
        auto bufHandle = ctx.getOrCreateStorageBufferHandle(item.func, so.slot, /*isRW=*/true);
        auto alignment = builder.getIntValue(builder.getUIntType(), 0);
        builder.emitByteAddressBufferStore(bufHandle, so.offset, alignment, store->getVal());
        store->removeAndDeallocate();
    }

    for (auto& item : rawAtomics)
    {
        auto atomicInst = item.inst;
        IRBuilder builder(atomicInst);
        builder.setInsertBefore(atomicInst);
        auto u32Type = builder.getUIntType();
        auto so = ctx.getPointerSlotAndOffset(builder, item.func, atomicInst->getOperand(0));
        auto bufHandle = ctx.getOrCreateStorageBufferHandle(item.func, so.slot, /*isRW=*/true);
        auto atomicFunc = _findOrCreateBufferAtomicFunc(module, atomicInst->getOp());

        auto toU32 = [&](IRInst* val) -> IRInst*
        {
            if (val->getDataType() == u32Type)
                return val;
            return builder.emitBitCast(u32Type, val);
        };

        IRInst* callInst = nullptr;
        switch (atomicInst->getOp())
        {
        case kIROp_AtomicLoad:
            {
                IRInst* args[] = {bufHandle, so.offset};
                callInst = builder.emitCallInst(u32Type, atomicFunc, 2, args);
            }
            break;
        case kIROp_AtomicStore:
            {
                IRInst* args[] = {bufHandle, so.offset, toU32(atomicInst->getOperand(1))};
                callInst = builder.emitCallInst(builder.getVoidType(), atomicFunc, 3, args);
            }
            break;
        case kIROp_AtomicCompareExchange:
            {
                IRInst* args[] = {
                    bufHandle,
                    so.offset,
                    toU32(atomicInst->getOperand(1)),
                    toU32(atomicInst->getOperand(2))};
                callInst = builder.emitCallInst(u32Type, atomicFunc, 4, args);
            }
            break;
        case kIROp_AtomicInc:
        case kIROp_AtomicDec:
            {
                IRInst* args[] = {bufHandle, so.offset, builder.getIntValue(u32Type, 1u)};
                callInst = builder.emitCallInst(u32Type, atomicFunc, 3, args);
            }
            break;
        default:
            {
                IRInst* args[] = {bufHandle, so.offset, toU32(atomicInst->getOperand(1))};
                callInst = builder.emitCallInst(u32Type, atomicFunc, 3, args);
            }
            break;
        }

        if (atomicInst->getOp() != kIROp_AtomicStore)
        {
            IRInst* finalRes = callInst;
            auto origType = atomicInst->getDataType();
            if (origType && origType != u32Type && !as<IRVoidType>(origType))
            {
                finalRes = builder.emitBitCast(origType, callInst);
            }
            atomicInst->replaceUsesWith(finalRes);
        }
        atomicInst->removeAndDeallocate();
    }

    // Prune dead pointer-arithmetic chains first so we only materialize escaping pointers.
    bool removedAny = true;
    while (removedAny)
    {
        removedAny = false;
        for (Index i = rawPtrArith.getCount() - 1; i >= 0; --i)
        {
            auto inst = rawPtrArith[i].inst;
            if (!inst)
                continue;
            if (!inst->hasUses())
            {
                inst->removeAndDeallocate();
                rawPtrArith[i].inst = nullptr;
                removedAny = true;
            }
        }
    }

    // Lower any surviving (escaping) raw-pointer arithmetic so slot is preserved when pointers
    // are passed to functions, stored to memory/locals, returned, phi'd, or compared.
    for (auto& item : rawPtrArith)
    {
        auto inst = item.inst;
        if (!inst || !inst->hasUses())
            continue;

        IRBuilder builder(inst);
        builder.setInsertBefore(inst);
        auto so = ctx.getPointerSlotAndOffset(builder, item.func, inst);
        if (so.offset->getParent() == inst->getParent())
        {
            setInsertAfterOrdinaryInst(&builder, so.offset);
        }
        else if (so.baseAddr && so.baseAddr->getParent() == inst->getParent())
        {
            setInsertAfterOrdinaryInst(&builder, so.baseAddr);
        }
        else if (so.slot->getParent() == inst->getParent())
        {
            setInsertAfterOrdinaryInst(&builder, so.slot);
        }
        else
        {
            builder.setInsertBefore(inst);
        }

        auto newPtr = ctx.packPointerFromSlotAndOffset(builder, inst->getDataType(), so);
        if (!is64Bit && as<IRBlock>(newPtr->getParent()))
        {
            ctx.slotOffsetCache.add(newPtr, so);
        }
        inst->replaceUsesWith(newPtr);
        inst->removeAndDeallocate();
    }

    return hasRawPointerAccess;
}

bool lowerRawPointersForWGSL(
    IRModule* module,
    TargetProgram* targetProgram,
    DiagnosticSink* sink)
{
    SLANG_UNUSED(sink);
    if (!isWGPUTarget(targetProgram->getTargetReq()))
        return false;

    if (!targetProgram->getOptionSet().getBoolOption(CompilerOptionName::WGSLBdaResourceTable))
        return false;

    HashSet<IRFunc*> reachableFuncs;
    List<IRFunc*> workList;
    for (auto inst : module->getGlobalInsts())
    {
        if (auto func = as<IRFunc>(inst))
        {
            if (func->findDecoration<IREntryPointDecoration>())
            {
                if (reachableFuncs.add(func))
                    workList.add(func);
            }
        }
    }
    if (workList.getCount() == 0)
    {
        for (auto inst : module->getGlobalInsts())
        {
            if (auto func = as<IRFunc>(inst))
            {
                if (reachableFuncs.add(func))
                    workList.add(func);
            }
        }
    }
    while (workList.getCount() > 0)
    {
        auto func = workList.getLast();
        workList.removeLast();
        for (auto block : func->getBlocks())
        {
            for (auto child : block->getChildren())
            {
                if (auto call = as<IRCall>(child))
                {
                    if (auto callee = as<IRFunc>(call->getCallee()))
                    {
                        if (reachableFuncs.add(callee))
                            workList.add(callee);
                    }
                }
            }
        }
    }

    return _lowerRawPointersForWGSLResourceTable(module, targetProgram, reachableFuncs);
}

static IRInst* _invertYOfWGSLVector(IRBuilder& builder, IRInst* originalVector)
{
    auto vectorType = as<IRVectorType>(originalVector->getDataType());
    SLANG_ASSERT(vectorType);
    auto elemType = vectorType->getElementType();
    IRInst* one = builder.getFloatValue(elemType, 1.0);
    IRInst* negOne = builder.getFloatValue(elemType, -1.0);
    auto elemCountInst = as<IRIntLit>(vectorType->getElementCount());
    int elemCount = elemCountInst ? (int)elemCountInst->getValue() : 4;
    ShortList<IRInst*> elements;
    for (int i = 0; i < elemCount; i++)
    {
        elements.add(i == 1 ? negOne : one);
    }
    auto scale = builder.emitMakeVector(
        vectorType,
        (UInt)elements.getCount(),
        elements.getArrayView().getBuffer());
    return builder.emitMul(vectorType, originalVector, scale);
}

static bool _isPositionSemantic(UnownedStringSlice name)
{
    return name.caseInsensitiveEquals(toSlice("position")) ||
           name.caseInsensitiveEquals(toSlice("sv_position"));
}

static bool _isPositionKey(IRInst* key)
{
    if (auto sysValDecor = key->findDecoration<IRTargetSystemValueDecoration>())
    {
        if (_isPositionSemantic(sysValDecor->getSemantic()))
            return true;
    }
    if (auto semDecor = key->findDecoration<IRSemanticDecoration>())
    {
        if (_isPositionSemantic(semDecor->getSemanticName()))
            return true;
    }
    return false;
}

void invertYOfWGSLVertexPositionOutput(IRModule* module)
{
    for (auto globalInst : module->getGlobalInsts())
    {
        auto func = as<IRFunc>(globalInst);
        if (!func)
            continue;
        auto entryPointDecor = func->findDecoration<IREntryPointDecoration>();
        if (!entryPointDecor || entryPointDecor->getProfile().getStage() != Stage::Vertex)
            continue;

        IRBuilder builder(module);
        if (as<IRVectorType>(func->getResultType()))
        {
            for (auto block : func->getBlocks())
            {
                if (auto ret = as<IRReturn>(block->getTerminator()))
                {
                    builder.setInsertBefore(ret);
                    auto originalVal = ret->getVal();
                    auto invertedVal = _invertYOfWGSLVector(builder, originalVal);
                    builder.replaceOperand(ret->getOperands(), invertedVal);
                }
            }
        }
        else if (auto structType = as<IRStructType>(func->getResultType()))
        {
            Index positionFieldIndex = -1;
            Index currentIndex = 0;
            IRStructKey* positionKey = nullptr;
            for (auto field : structType->getFields())
            {
                if (_isPositionKey(field->getKey()))
                {
                    positionFieldIndex = currentIndex;
                    positionKey = field->getKey();
                    break;
                }
                currentIndex++;
            }
            if (positionFieldIndex != -1)
            {
                for (auto block : func->getBlocks())
                {
                    for (auto inst : block->getChildren())
                    {
                        if (auto store = as<IRStore>(inst))
                        {
                            if (auto fieldAddr = as<IRFieldAddress>(store->getPtr()))
                            {
                                if (fieldAddr->getField() == positionKey)
                                {
                                    builder.setInsertBefore(store);
                                    auto originalVal = store->getVal();
                                    if (as<IRVectorType>(originalVal->getDataType()))
                                    {
                                        auto invertedVal = _invertYOfWGSLVector(builder, originalVal);
                                        builder.replaceOperand(&store->val, invertedVal);
                                    }
                                }
                            }
                        }
                        else if (inst->getOp() == kIROp_MakeStruct && inst->getDataType() == structType)
                        {
                            if ((UInt)positionFieldIndex < inst->getOperandCount())
                            {
                                auto posVal = inst->getOperand(positionFieldIndex);
                                if (as<IRVectorType>(posVal->getDataType()))
                                {
                                    builder.setInsertBefore(inst);
                                    auto invertedVal = _invertYOfWGSLVector(builder, posVal);
                                    builder.replaceOperand(
                                        inst->getOperands() + positionFieldIndex,
                                        invertedVal);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace Slang
