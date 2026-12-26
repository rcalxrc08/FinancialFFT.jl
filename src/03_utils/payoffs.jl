const VanillaPayoff = Union{EuropeanOption, EuropeanOptionSmile}
const BinaryPayoff = Union{BinaryEuropeanOption, BinaryEuropeanOptionSmile}
const SmilePayoff = Union{EuropeanOptionSmile, BinaryEuropeanOptionSmile}
const FourierPayoff = Union{VanillaPayoff, BinaryPayoff}
function call_to_put(C, S0_adj, df, opt::EuropeanOption)
    adj = @muladd opt.K * df - S0_adj
    return ifelse(opt.isCall, C, C + adj)
end

function call_to_put(C, S0_adj, df, opt::EuropeanOptionSmile)
    return @. ifelse(opt.isCall, C, C - S0_adj + opt.K * df)
end

function call_to_put(C, _, df, opt::BinaryEuropeanOption)
    return ifelse(opt.isCall, C, df - C)
end

function call_to_put(C, _, df, opt::BinaryEuropeanOptionSmile)
    return @. ifelse(opt.isCall, C, df - C)
end

# The price of an option from p, its put per unit of discounted strike (of discount for a binary), for the methods that price the put (COS and the
# density methods): the scale and the parity of a call in one broadcast, one kernel on the device (#160).
option_from_put(p, S0_adj, df, opt::VanillaPayoff) = vanilla_from_put.(p, S0_adj, df, opt.K, opt.isCall)
option_from_put(p, _, df, opt::BinaryPayoff) = binary_from_put.(p, df, opt.isCall)
@inline vanilla_from_put(p, S0_adj, df, K, is_call) = (P = K * p * df; ifelse(is_call, P + S0_adj - K * df, P))
@inline binary_from_put(p, df, is_call) = (P = p * df; ifelse(is_call, df - P, P))
