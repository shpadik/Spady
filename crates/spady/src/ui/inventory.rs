//! The player's inventory: 36 slots, the first nine of which are the hotbar,
//! plus the crafting grid, the armor slots and the offhand.
//!
//! Slot numbering follows Bedrock's player container: `0..9` is the hotbar,
//! `9..36` the three rows of the main grid. The selected hotbar slot is what
//! the hand holds.
//!
//! Two touch behaviours, as Bedrock's two inventory layouts have:
//!
//! * Classic: the first tap on a filled slot picks its stack up (the slot is
//!   highlighted while it waits), the next tap drops it into the tapped slot
//!   (merging into a stack of the same item, or swapping with a different
//!   one), and tapping the picked-up slot again puts it back. A creative
//!   entry picked up places a full stack; a stack dropped on the creative
//!   list is destroyed, as in Bedrock's creative mode.
//! * Pocket: one tap moves a stack between the hotbar and the inventory
//!   (and a creative entry straight into the hotbar).
//!
//! Armor slots and the offhand only take armor, shields and the like, which
//! do not exist yet, so a block is refused there. The crafting grid holds
//! items but has no recipes yet: the result slot stays empty, and whatever is
//! left in the grid goes back to the inventory when the screen closes.
//! Nothing is ever lost except by dropping it on the creative list.

use super::layout::SlotRef;

/// Number of hotbar slots.
pub const HOTBAR_SLOTS: usize = 9;

/// Number of slots in the main grid above the hotbar.
pub const GRID_SLOTS: usize = 27;

/// Every inventory slot the player has.
pub const SLOTS: usize = HOTBAR_SLOTS + GRID_SLOTS;

/// Crafting grid slots kept (3x3; the 2x2 grid uses the first four).
pub const CRAFT_SLOTS: usize = 9;

/// Largest stack of one item.
pub const MAX_STACK: u8 = 64;

/// Something that can sit in a slot.
///
/// Only blocks exist so far, identified by the same small ids the mesher and
/// the terrain shader use, so the icon, the hand and the world agree on the
/// colour of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Item {
    /// A placeable block, by the world's block id.
    Block(u16),
}

impl Item {
    /// Display name, as Bedrock's English item names.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Item::Block(1) => "Stone",
            Item::Block(2) => "Dirt",
            Item::Block(3) => "Grass Block",
            Item::Block(4) => "Water",
            Item::Block(_) => "Block",
        }
    }

    /// The block id this item draws as, in the inventory and in the hand.
    #[must_use]
    pub fn block_id(self) -> u16 {
        match self {
            Item::Block(id) => id,
        }
    }
}

/// Every item the creative inventory offers, in Bedrock's creative order.
pub const CREATIVE_ITEMS: [Item; 4] = [
    Item::Block(1),
    Item::Block(3),
    Item::Block(2),
    Item::Block(4),
];

/// An item and how many of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ItemStack {
    pub item: Item,
    /// Always `1..=MAX_STACK`.
    pub count: u8,
}

impl ItemStack {
    #[must_use]
    pub fn new(item: Item, count: u8) -> Self {
        Self {
            item,
            count: count.clamp(1, MAX_STACK),
        }
    }
}

/// What the last tap picked up, waiting for a drop target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Picked {
    /// A stack still sitting in its slot.
    Slot(SlotRef),
    /// A creative entry: an endless source of full stacks.
    Creative(Item),
}

/// The player's slots, the selected hotbar slot and a picked-up stack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inventory {
    slots: [Option<ItemStack>; SLOTS],
    craft: [Option<ItemStack>; CRAFT_SLOTS],
    selected: usize,
    picked: Option<Picked>,
}

impl Default for Inventory {
    fn default() -> Self {
        Self {
            slots: [None; SLOTS],
            craft: [None; CRAFT_SLOTS],
            selected: 0,
            picked: None,
        }
    }
}

impl Inventory {
    /// What a new player starts with: one full stack of every block the world
    /// can show, in the first hotbar slots.
    #[must_use]
    pub fn starter() -> Self {
        let mut inventory = Self::default();
        for (slot, id) in [1_u16, 2, 3, 4].into_iter().enumerate() {
            inventory.slots[slot] = Some(ItemStack::new(Item::Block(id), MAX_STACK));
        }
        inventory
    }

    /// The stack in any slot. Armor, offhand, the crafting result and
    /// creative entries are always empty.
    #[must_use]
    pub fn get(&self, slot: SlotRef) -> Option<ItemStack> {
        match slot {
            SlotRef::Inv(i) => self.slots.get(i).copied().flatten(),
            SlotRef::Craft(i) => self.craft.get(i).copied().flatten(),
            _ => None,
        }
    }

    fn set(&mut self, slot: SlotRef, stack: Option<ItemStack>) {
        match slot {
            SlotRef::Inv(i) if i < SLOTS => self.slots[i] = stack,
            SlotRef::Craft(i) if i < CRAFT_SLOTS => self.craft[i] = stack,
            _ => {}
        }
    }

    /// Whether `slot` can hold `item`.
    #[must_use]
    pub fn accepts(slot: SlotRef, _item: Item) -> bool {
        // Blocks are all there is: armor, shields and totems come later.
        matches!(slot, SlotRef::Inv(_) | SlotRef::Craft(_))
    }

    #[must_use]
    pub fn slot(&self, index: usize) -> Option<ItemStack> {
        self.get(SlotRef::Inv(index))
    }

    pub fn set_slot(&mut self, index: usize, stack: Option<ItemStack>) {
        self.set(SlotRef::Inv(index), stack);
    }

    /// The selected hotbar slot, `0..HOTBAR_SLOTS`.
    #[must_use]
    pub fn selected(&self) -> usize {
        self.selected
    }

    /// Selects a hotbar slot; anything out of range is ignored.
    pub fn select(&mut self, index: usize) {
        if index < HOTBAR_SLOTS {
            self.selected = index;
        }
    }

    /// Moves the selection by `steps`, wrapping like a mouse wheel does.
    pub fn scroll(&mut self, steps: i32) {
        let n = HOTBAR_SLOTS as i32;
        self.selected = (self.selected as i32 + steps).rem_euclid(n) as usize;
    }

    /// What the hand holds.
    #[must_use]
    pub fn held(&self) -> Option<ItemStack> {
        self.slot(self.selected)
    }

    /// What is waiting for a drop target, if anything.
    #[must_use]
    pub fn picked(&self) -> Option<Picked> {
        self.picked
    }

    /// The stack a pick refers to, for its name and icon.
    #[must_use]
    pub fn picked_stack(&self) -> Option<ItemStack> {
        match self.picked? {
            Picked::Slot(slot) => self.get(slot),
            Picked::Creative(item) => Some(ItemStack::new(item, MAX_STACK)),
        }
    }

    /// Classic: one tap on `slot`. `creative` resolves a creative entry
    /// index to its item.
    pub fn tap(&mut self, slot: SlotRef, creative: &dyn Fn(usize) -> Option<Item>) {
        let Some(picked) = self.picked else {
            match slot {
                SlotRef::Creative(n) => self.picked = creative(n).map(Picked::Creative),
                _ if self.get(slot).is_some() => self.picked = Some(Picked::Slot(slot)),
                _ => {}
            }
            return;
        };
        match (picked, slot) {
            (Picked::Slot(from), to) if from == to => self.picked = None,
            // Dropping a stack on the creative list destroys it.
            (Picked::Slot(from), SlotRef::Creative(_)) => {
                self.set(from, None);
                self.picked = None;
            }
            (Picked::Creative(_), SlotRef::Creative(n)) => {
                self.picked = creative(n).map(Picked::Creative);
            }
            (_, to) if !Self::accepts(to, Item::Block(0)) => {}
            (Picked::Creative(item), to) => {
                // Creative always places a full stack, replacing the target.
                self.set(to, Some(ItemStack::new(item, MAX_STACK)));
                self.picked = None;
            }
            (Picked::Slot(from), to) => {
                self.move_stack(from, to);
                self.picked = None;
            }
        }
    }

    /// Moves or merges `from` into `to`, swapping different items.
    fn move_stack(&mut self, from: SlotRef, to: SlotRef) {
        match (self.get(from), self.get(to)) {
            (Some(moving), Some(target)) if moving.item == target.item => {
                let room = MAX_STACK - target.count;
                let moved = room.min(moving.count);
                self.set(to, Some(ItemStack::new(target.item, target.count + moved)));
                self.set(
                    from,
                    (moving.count > moved)
                        .then(|| ItemStack::new(moving.item, moving.count - moved)),
                );
            }
            (moving, target) => {
                self.set(to, moving);
                self.set(from, target);
            }
        }
    }

    /// The first empty inventory slot in `range`.
    fn free_in(&self, range: std::ops::Range<usize>) -> Option<usize> {
        range.into_iter().find(|i| self.slots[*i].is_none())
    }

    /// Pocket: one tap quick-moves. A hotbar stack goes to the inventory, an
    /// inventory or crafting stack to the hotbar (the selected slot when the
    /// hotbar is full), and a creative entry puts a full stack in the hotbar.
    pub fn quick_move(&mut self, slot: SlotRef, creative: &dyn Fn(usize) -> Option<Item>) {
        self.picked = None;
        match slot {
            SlotRef::Creative(n) => {
                if let Some(item) = creative(n) {
                    let to = self.free_in(0..HOTBAR_SLOTS).unwrap_or(self.selected);
                    self.slots[to] = Some(ItemStack::new(item, MAX_STACK));
                }
            }
            SlotRef::Inv(i) if i < HOTBAR_SLOTS && self.slots[i].is_some() => {
                if let Some(to) = self.free_in(HOTBAR_SLOTS..SLOTS) {
                    self.move_stack(slot, SlotRef::Inv(to));
                }
            }
            SlotRef::Inv(_) | SlotRef::Craft(_) if self.get(slot).is_some() => {
                let to = self.free_in(0..HOTBAR_SLOTS).unwrap_or(self.selected);
                self.move_stack(slot, SlotRef::Inv(to));
            }
            _ => {}
        }
    }

    /// Drops a pending pick-up and returns crafting leftovers to the
    /// inventory, as closing the screen does. A crafting stack with no room
    /// left stays in the grid rather than vanish.
    pub fn close_screen(&mut self) {
        self.picked = None;
        for i in 0..CRAFT_SLOTS {
            if let Some(stack) = self.craft[i] {
                if let Some(to) = self.free_in(0..SLOTS) {
                    self.slots[to] = Some(stack);
                    self.craft[i] = None;
                }
            }
        }
    }

    /// Drops a pending pick-up only.
    pub fn cancel_pick(&mut self) {
        self.picked = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none(_: usize) -> Option<Item> {
        None
    }

    fn creative(n: usize) -> Option<Item> {
        CREATIVE_ITEMS.get(n).copied()
    }

    fn total(inventory: &Inventory) -> u32 {
        (0..SLOTS)
            .filter_map(|i| inventory.slot(i))
            .chain((0..CRAFT_SLOTS).filter_map(|i| inventory.get(SlotRef::Craft(i))))
            .map(|s| u32::from(s.count))
            .sum()
    }

    fn tap(inventory: &mut Inventory, slot: usize) {
        inventory.tap(SlotRef::Inv(slot), &none);
    }

    #[test]
    fn the_starter_kit_holds_every_world_block_in_the_hotbar() {
        let inventory = Inventory::starter();
        let ids: Vec<_> = (0..4)
            .map(|i| inventory.slot(i).unwrap().item.block_id())
            .collect();
        assert_eq!(ids, [1, 2, 3, 4]);
        assert_eq!(inventory.held().unwrap().item, Item::Block(1));
        assert!((4..SLOTS).all(|i| inventory.slot(i).is_none()));
    }

    #[test]
    fn selection_stays_on_the_hotbar_and_wraps_when_scrolled() {
        let mut inventory = Inventory::starter();
        inventory.select(8);
        assert_eq!(inventory.selected(), 8);
        inventory.select(9);
        assert_eq!(inventory.selected(), 8, "grid slots cannot be held");
        inventory.scroll(1);
        assert_eq!(inventory.selected(), 0);
        inventory.scroll(-1);
        assert_eq!(inventory.selected(), 8);
        assert_eq!(inventory.held(), None);
    }

    #[test]
    fn tap_then_tap_moves_a_stack_into_an_empty_slot() {
        let mut inventory = Inventory::starter();
        tap(&mut inventory, 0);
        assert_eq!(inventory.picked(), Some(Picked::Slot(SlotRef::Inv(0))));
        tap(&mut inventory, 20);
        assert_eq!(inventory.picked(), None);
        assert_eq!(inventory.slot(0), None);
        assert_eq!(inventory.slot(20).unwrap().item, Item::Block(1));
        assert_eq!(total(&inventory), 4 * 64);
    }

    #[test]
    fn tapping_a_different_item_swaps_and_tapping_the_same_slot_puts_it_back() {
        let mut inventory = Inventory::starter();
        tap(&mut inventory, 0);
        tap(&mut inventory, 1);
        assert_eq!(inventory.slot(0).unwrap().item, Item::Block(2));
        assert_eq!(inventory.slot(1).unwrap().item, Item::Block(1));
        tap(&mut inventory, 2);
        tap(&mut inventory, 2);
        assert_eq!(inventory.slot(2).unwrap().item, Item::Block(3));
        assert_eq!(inventory.picked(), None);
    }

    #[test]
    fn same_items_merge_up_to_a_full_stack_and_keep_the_rest() {
        let mut inventory = Inventory::default();
        inventory.set_slot(0, Some(ItemStack::new(Item::Block(1), 40)));
        inventory.set_slot(1, Some(ItemStack::new(Item::Block(1), 50)));
        tap(&mut inventory, 0);
        tap(&mut inventory, 1);
        assert_eq!(inventory.slot(1).unwrap().count, 64);
        assert_eq!(inventory.slot(0).unwrap().count, 26);
        assert_eq!(total(&inventory), 90);
    }

    #[test]
    fn empty_slots_cannot_be_picked_and_armor_refuses_blocks() {
        let mut inventory = Inventory::starter();
        tap(&mut inventory, 30);
        assert_eq!(inventory.picked(), None);
        tap(&mut inventory, 0);
        inventory.tap(SlotRef::Armor(0), &none);
        inventory.tap(SlotRef::Offhand, &none);
        inventory.tap(SlotRef::CraftResult, &none);
        assert_eq!(inventory.picked(), Some(Picked::Slot(SlotRef::Inv(0))));
        inventory.cancel_pick();
        assert_eq!(inventory, Inventory::starter());
    }

    #[test]
    fn creative_entries_place_full_stacks_and_the_creative_list_destroys() {
        let mut inventory = Inventory::default();
        inventory.tap(SlotRef::Creative(1), &creative);
        assert_eq!(inventory.picked(), Some(Picked::Creative(Item::Block(3))));
        inventory.tap(SlotRef::Inv(5), &creative);
        assert_eq!(inventory.slot(5), Some(ItemStack::new(Item::Block(3), 64)));
        tap(&mut inventory, 5);
        inventory.tap(SlotRef::Creative(0), &creative);
        assert_eq!(inventory.slot(5), None);
    }

    #[test]
    fn crafting_holds_items_and_closing_returns_them() {
        let mut inventory = Inventory::starter();
        tap(&mut inventory, 0);
        inventory.tap(SlotRef::Craft(3), &none);
        assert_eq!(inventory.slot(0), None);
        assert_eq!(
            inventory.get(SlotRef::Craft(3)).unwrap().item,
            Item::Block(1)
        );
        assert_eq!(inventory.get(SlotRef::CraftResult), None, "no recipes yet");
        inventory.close_screen();
        assert_eq!(inventory.get(SlotRef::Craft(3)), None);
        assert_eq!(inventory.slot(0).unwrap().item, Item::Block(1));
        assert_eq!(total(&inventory), 4 * 64);
    }

    #[test]
    fn pocket_taps_move_between_hotbar_and_inventory() {
        let mut inventory = Inventory::starter();
        inventory.quick_move(SlotRef::Inv(1), &none);
        assert_eq!(inventory.slot(1), None);
        assert_eq!(inventory.slot(9).unwrap().item, Item::Block(2));
        inventory.quick_move(SlotRef::Inv(9), &none);
        assert_eq!(inventory.slot(1).unwrap().item, Item::Block(2));
        inventory.quick_move(SlotRef::Creative(0), &creative);
        assert_eq!(inventory.slot(4).unwrap().item, Item::Block(1));
        assert_eq!(total(&inventory), 5 * 64);
    }

    #[test]
    fn the_hand_follows_moves_into_the_selected_slot() {
        let mut inventory = Inventory::starter();
        inventory.select(5);
        assert_eq!(inventory.held(), None);
        tap(&mut inventory, 2);
        tap(&mut inventory, 5);
        assert_eq!(inventory.held().unwrap().item, Item::Block(3));
    }
}
