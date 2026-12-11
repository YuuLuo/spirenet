using System;
using System.Collections.Generic;
using System.Linq;
using System.Linq.Expressions;
using System.Reflection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.ValueProps;

namespace SpireHost.Driver;

/// <summary>
/// Game members that changed between v0.114.0 and v0.115.0, resolved once by reflection so the same binary runs on
/// both builds. A direct reference to a member the running sts2.dll lacks makes the JIT reject the whole calling
/// method (MissingMethodException / MissingFieldException); on v0.115.0 that failed every decision in
/// IsRelicTriggerArmed and every combat decision in the card damage previews and CalcCombatSeat.
///
/// v0.114.0: MelodyCmd.PlayedThisTurn(Player, CardTag), PlayedChoThisTurn(Player), PlayedKiThisTurn(Player);
///           ConductorsBaton._triggeredThisTurn (bool, once per turn);
///           CreatureCmd.GetDamageResultsPreview(runState, combatState, target, damage, props, dealer, cardSource).
/// v0.115.0: melodies are held state: MelodyCmd.HasMelody(Player, CardTag), HasChoMelody(Player), HasKiMelody(Player)
///           (WahBlast.HitsTwice = HasChoMelody(Owner) || HasKiMelody(Owner));
///           ConductorsBaton keeps HashSet _triggeredCompletions, cleared in BeforeSideTurnStart, and triggers once per
///           new melody completion (AfterCardPlayed), so it can fire again within a turn;
///           GetDamageResultsPreview takes a trailing DamagePreviewTiming (None / Immediate / Poison), passed to
///           Hook.ModifyHpLost. Card previews (DamageVar / CalculatedDamageVar / OstyDamageVar.UpdateCardPreview) pass
///           Immediate; PoisonPower.CalculateTotalDamageNextTurn passes Poison.
/// </summary>
internal static class GameApiCompat
{
    private const BindingFlags StaticAny = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static;
    private const BindingFlags InstanceAny = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;

    private static readonly Func<Player, CardTag, bool> MelodyByTag =
        Bind<Func<Player, CardTag, bool>>(typeof(MelodyCmd), new[] { typeof(Player), typeof(CardTag) },
            "PlayedThisTurn", "HasMelody");

    private static readonly Func<Player, bool> ChoMelody =
        Bind<Func<Player, bool>>(typeof(MelodyCmd), new[] { typeof(Player) }, "PlayedChoThisTurn", "HasChoMelody");

    private static readonly Func<Player, bool> KiMelody =
        Bind<Func<Player, bool>>(typeof(MelodyCmd), new[] { typeof(Player) }, "PlayedKiThisTurn", "HasKiMelody");

    private static readonly FieldInfo? BatonTriggeredThisTurn =
        typeof(ConductorsBaton).GetField("_triggeredThisTurn", InstanceAny) is { FieldType: var t } f && t == typeof(bool)
            ? f
            : null;

    private static readonly Func<IRunState, ICombatState?, Creature, decimal, ValueProp, Creature?, CardModel?, List<DamageResult>>
        CardDamagePreview = BindDamagePreview();

    /// <summary>The melody symbol the Fool's combat UI shows for <paramref name="tag"/> (Wah / Cho / Ki).</summary>
    public static bool Melody(Player player, CardTag tag) => MelodyByTag(player, tag);

    /// <summary>WahBlast's HitsTwice predicate: a Cho or Ki melody.</summary>
    public static bool ChoOrKiMelody(Player player) => ChoMelody(player) || KiMelody(player);

    /// <summary>
    /// True when Conductor's Baton can still trigger this turn. v0.114.0: not yet triggered this turn.
    /// v0.115.0: it triggers on every new melody completion, so it is always armed in combat.
    /// </summary>
    public static bool ConductorsBatonArmed(ConductorsBaton baton) =>
        BatonTriggeredThisTurn == null || !(bool)BatonTriggeredThisTurn.GetValue(baton)!;

    /// <summary>CreatureCmd.GetDamageResultsPreview as a card preview computes it (Immediate timing on v0.115.0).</summary>
    public static List<DamageResult> GetCardDamageResultsPreview(IRunState runState, ICombatState? combatState,
        Creature target, decimal damage, ValueProp props, Creature? dealer, CardModel? cardSource) =>
        CardDamagePreview(runState, combatState, target, damage, props, dealer, cardSource);

    private static T Bind<T>(Type owner, Type[] args, params string[] names) where T : Delegate
    {
        foreach (string name in names)
        {
            MethodInfo? m = owner.GetMethod(name, StaticAny, null, args, null);
            if (m != null && m.ReturnType == typeof(bool))
            {
                return (T)Delegate.CreateDelegate(typeof(T), m);
            }
        }
        throw new MissingMethodException(owner.FullName, string.Join(" / ", names));
    }

    private static Func<IRunState, ICombatState?, Creature, decimal, ValueProp, Creature?, CardModel?, List<DamageResult>>
        BindDamagePreview()
    {
        Type[] legacy =
        {
            typeof(IRunState), typeof(ICombatState), typeof(Creature), typeof(decimal), typeof(ValueProp),
            typeof(Creature), typeof(CardModel),
        };
        MethodInfo? m7 = typeof(CreatureCmd).GetMethod("GetDamageResultsPreview", StaticAny, null, legacy, null);
        if (m7 != null)
        {
            return (Func<IRunState, ICombatState?, Creature, decimal, ValueProp, Creature?, CardModel?, List<DamageResult>>)
                Delegate.CreateDelegate(
                    typeof(Func<IRunState, ICombatState?, Creature, decimal, ValueProp, Creature?, CardModel?, List<DamageResult>>), m7);
        }
        MethodInfo m8 = typeof(CreatureCmd).GetMethods(StaticAny).Single(m =>
            m.Name == "GetDamageResultsPreview"
            && m.GetParameters() is { Length: 8 } p
            && p.Take(7).Select(x => x.ParameterType).SequenceEqual(legacy)
            && p[7].ParameterType.IsEnum
            && p[7].ParameterType.Name == "DamagePreviewTiming");
        Type timing = m8.GetParameters()[7].ParameterType;
        ParameterExpression[] args = legacy.Select((t, i) => Expression.Parameter(t, "a" + i)).ToArray();
        MethodCallExpression call = Expression.Call(m8,
            args.Cast<Expression>().Append(Expression.Constant(Enum.Parse(timing, "Immediate"), timing)));
        return Expression.Lambda<Func<IRunState, ICombatState?, Creature, decimal, ValueProp, Creature?, CardModel?, List<DamageResult>>>(
            call, args).Compile();
    }
}
